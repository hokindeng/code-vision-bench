#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["harbor==0.31.0"]
# ///
"""Test a coding agent on Code Vision Bench. You need Linux, Docker and uv.

    uv run bench.py check                        nine known answers, no model: is this machine ready?
    uv run bench.py codex [MODEL]                Codex, with your login or OPENAI_API_KEY
    uv run bench.py claude-code [MODEL]          Claude Code, with CLAUDE_CODE_OAUTH_TOKEN or ANTHROPIC_API_KEY
    uv run bench.py openai/YOUR-MODEL            any model, in a simple agent that is in this file
    uv run bench.py my_agent.py                  your own agent: a file with a function agent(instruction, shell)

    --sample                                     nine samples, one of each task, in place of two short ones
    --all                                        all 303 samples

    uv run bench.py resume jobs/JOB              go on with an interrupted job
    uv run bench.py report jobs/JOB [...]        print the table again, --json FILE also writes it

Other options go to `harbor run`, for example `-n 4` for four samples at a time.

YOUR OWN AGENT is a file with one function. Give the instruction to your agent, and let it use the shell:

    def agent(instruction, shell):
        shell("ls /task")                        runs a command where the video is, returns its exit code and output
        shell.read("/input/initial-00.png")      returns the bytes of a file, for example a picture

    uv run --with PACKAGE bench.py my_agent.py   if your agent needs a package

YOUR OWN SERVER, such as vLLM: set OPENAI_BASE_URL=http://localhost:8000/v1 and OPENAI_API_KEY, then openai/YOUR-MODEL.

HOW SCORES ARE COMBINED. The table is the only aggregate that matches the paper. Harbor's own mean does not: HOTA
adds up detection and association counts over all videos, and EPE divides the summed error by the number of valid
pixels. The other seven metrics are plain means over the samples of a task. A sample without a valid answer counts with
the paper's fixed substitute score, also after an error of the agent or its model. There is no overall number. If a
sample was run more than once, its first attempt counts. The two columns of the paper appear only where every sample of
the task was scored. They are its first attempts, because one run of your agent is a first attempt too.
"""

import argparse
import asyncio
import base64
import importlib.util
import inspect
import json
import math
import mimetypes
import os
import pathlib
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

from harbor.agents.base import BaseAgent

CONFIGS = "https://github.com/hokindeng/code-vision-bench/blob/v1.0/configs/"
SIZES = {"oracle": 9, "quick": 2, "sample": 9, "full": 303}
BUSY = "network_mode='allowlist' is not supported"  # Harbor's network test takes over 30 seconds on a busy machine
TASKS = {  # folder name: (metric, higher is better, inputs, agent in the paper, specialist in the paper)
    "segmentation": ("J&F", True, 30, 0.7654, 0.7311),
    "single-object-tracking": ("success_AUC", True, 31, 0.7142, 0.7328),
    "multi-object-tracking": ("HOTA", True, 13, 0.3692, 0.5158),
    "point-tracking": ("AJ", True, 75, 0.7490, 0.7066),
    "optical-flow": ("EPE", False, 12, 5.3032, 1.6900),
    "depth": ("AbsRel", False, 9, 0.1270, 0.2065),
    "camera-trajectory": ("ATE_RMSE", False, 11, 0.1157, 0.1259),
    "repetition-counting": ("normalized_MAE", False, 24, 2.6425, 0.8262),
    "moment-retrieval": ("moment_mAP", True, 98, 0.5787, 0.4343),
}

# Hosts that lead to reference answers when a run opens them, and the tasks concerned.
GITHUB = ("moment-retrieval", "single-object-tracking")
ANSWER_HOSTS = {
    "huggingface.co": tuple(TASKS),
    "hf.co": tuple(TASKS),
    "googleapis.com": ("point-tracking",),
    "github.com": GITHUB,
    "githubusercontent.com": GITHUB,
    "pypi.org": GITHUB,
    "pythonhosted.org": GITHUB,
    "debian.org": GITHUB,
}


def aggregate(task, scores):
    """The paper's value for one task. scores: [{"value": ..., "statistics": {...}}, ...], one per input."""
    statistics = [s["statistics"] for s in scores]
    if task == "optical-flow":
        return sum(s["error_sum"] for s in statistics) / sum(s["pixels"] for s in statistics)
    if task == "multi-object-tracking":
        videos, total = [s["hota"] for s in statistics], 0.0
        for i in range(19):  # localisation thresholds 0.05 to 0.95
            tp, fn, fp = (sum(v[k][i] for v in videos) for k in ("HOTA_TP", "HOTA_FN", "HOTA_FP"))
            association = sum(v["AssA"][i] * v["HOTA_TP"][i] for v in videos) / max(1, tp)
            total += math.sqrt(tp / max(1, tp + fn + fp) * association)
        return total / 19
    return sum(s["value"] for s in scores) / len(scores)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def system_of(result):
    info = result.get("agent_info") or {}
    model = (info.get("model_info") or {}).get("name")
    return (info.get("name") or "unknown agent") + (f", {model}" if model else "")


def input_name(trial, result):
    return result.get("task_name", trial.name).split("/")[-1]


def answer_hosts(trial, result):
    """Hosts that this trial opened and that lead to the reference answer of its own task."""
    config = result.get("config") or {}
    hosts = {h for part in ("agent", "environment") for h in (config.get(part) or {}).get("extra_allowed_hosts") or []}
    try:  # the host of a built-in agent's model, which Harbor adds itself
        hosts |= set(
            re.findall(
                r"Allowlisting inference host '([^']+)'",
                (trial / "trial.log").read_text(encoding="utf-8", errors="replace"),
            )
        )
    except OSError:
        pass
    task = input_name(trial, result).split("__")[0]
    return {
        h
        for h in hosts
        for known, tasks in ANSWER_HOSTS.items()
        if task in tasks and ("." + h.lower()).endswith("." + known)
    }


def again(folder, trials):
    """The command that repeats the trials without a score, if their errors tell them from the trials with one."""
    error = lambda result: (result.get("exception_info") or {}).get("exception_type")  # noqa: E731
    lost = {error(r) for _, r, s in trials if s is None}
    if None in lost or lost & {error(r) for _, r, s in trials if s is not None}:
        return None
    return " ".join(["uv run bench.py resume", shlex.quote(str(folder)), *(f"-f {e}" for e in sorted(lost))])


def read_jobs(folders):
    """({system: {input name: score}}, {system: {input name: why there is no score}}, {system: {host: tasks}}, notes)"""
    trials, notes, opened = [], [], {}
    for folder in folders:
        found = [p.parent for p in sorted(folder.glob("*/result.json"))]
        if not found:
            sys.exit(
                f"No finished trial in {folder}. Is this the folder of one job, for example jobs/first? "
                "If it is, no trial got as far as a result: run the same harbor command again and read its error."
            )
        found = [(t, read_json(t / "result.json") or {}, read_json(t / "verifier/score.json")) for t in found]
        if any(s is None for _, _, s in found) and (command := again(folder, found)):
            notes.append(f"To run the inputs without a score again: {command}")
        trials += found
    scored, lost = {}, {}
    for trial, result, score in sorted(trials, key=lambda t: t[1].get("started_at") or ""):
        system = system_of(result)
        scores, failures = scored.setdefault(system, {}), lost.setdefault(system, {})
        if system != "oracle":
            for host in answer_hosts(trial, result):
                opened.setdefault(system, {}).setdefault(host, set()).add(input_name(trial, result).split("__")[0])
        if score is None or score.get("schema") != "code-vision.score.v1":
            failures.setdefault(
                input_name(trial, result), (result.get("exception_info") or {}).get("exception_type") or "no score.json"
            )
        elif score["name"] in scores:
            notes.append(f"{score['name']} was run more than once. The first attempt counts; {trial.name} is not used.")
        else:
            scores[score["name"]] = score
    for system, failures in lost.items():
        for name in set(failures) & set(scored[system]):
            del failures[name]
    return scored, lost, opened, notes


def table(scores):
    rows = []
    for task, (metric, up, total, agent, specialist) in TASKS.items():
        group = [s for s in scores.values() if s["task"] == task]
        if not group:
            continue
        complete = len(group) == total
        rows.append(
            {
                "task": task,
                "metric": metric,
                "higher_is_better": up,
                "scored": len(group),
                "total": total,
                "delivered": sum(s["valid"] for s in group),
                "score": aggregate(task, group),
                "paper_agent": agent if complete else None,
                "paper_specialist": specialist if complete else None,
            }
        )
    return rows


def show(rows):
    head = ("Task", "Metric", "Scored", "Delivered", "Score", "Paper, first attempt: agent", "specialist")
    number = lambda x: "" if x is None else f"{x:.4f}"  # noqa: E731
    lines = [head] + [
        (
            r["task"],
            f"{r['metric']} {'↑' if r['higher_is_better'] else '↓'}",
            f"{r['scored']}/{r['total']}",
            str(r["delivered"]),
            number(r["score"]),
            number(r["paper_agent"]),
            number(r["paper_specialist"]),
        )
        for r in rows
    ]
    if not any(r["paper_agent"] is not None for r in rows):
        lines = [line[:5] for line in lines]
    widths = [max(map(len, column)) for column in zip(*lines)]
    for line in lines:
        print(
            "  ".join(
                cell.ljust(w) if i < 2 else cell.rjust(w) for i, (cell, w) in enumerate(zip(line, widths))
            ).rstrip()
        )


def report(jobs, json_file=None):
    scored, lost, opened, notes = read_jobs(jobs)
    out = []
    for system, scores in scored.items():
        rows = table(scores)
        hosts = {host: sorted(tasks) for host, tasks in sorted(opened.get(system, {}).items())}
        out.append({"system": system, "rows": rows, "without_score": lost[system], "opened_answer_hosts": hosts})
        print(f"\n{system}")
        if rows:
            show(rows)
        if any(r["scored"] != r["total"] for r in rows):
            print("Not every sample was scored, so this is not a result to compare with the paper.")
        if lost[system]:
            print(f"{len(lost[system])} samples without a score. They are not in the table:")
            for name, reason in sorted(lost[system].items()):
                print(f"  {name}: {reason}")
        for host, tasks in hosts.items():
            print(
                f"{host} was open. It leads to reference answers of {', '.join(tasks)}. Say so when you report these rows."
            )
    for note in notes:
        print(note)
    if json_file:
        json_file.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if any(scored.values()) else 2


class Shell:
    """What your function gets. shell("ls") runs in the container and returns the exit code and the output as text."""

    def __init__(self, environment, loop, log):
        self.environment, self.loop, self.log, self.over = environment, loop, log, False

    def _wait(self, coroutine):
        if self.over:
            coroutine.close()
            raise TimeoutError("The time for this sample is over.")
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result()

    def __call__(self, command, limit=20000):
        result = self._wait(self.environment.exec(command, cwd="/work"))
        output = (result.stdout or "") + (result.stderr or "")
        with open(self.log, "a", encoding="utf-8") as file:
            file.write(json.dumps({"command": command, "exit_code": result.return_code, "output": output}) + "\n")
        return f"exit code {result.return_code}\n{output[-limit:]}"

    def read(self, path):
        """The bytes of a file in the container, for example a picture."""
        with tempfile.TemporaryDirectory() as folder:
            target = pathlib.Path(folder) / "file"
            self._wait(self.environment.download_file(path, target))
            return target.read_bytes()


RULE = """Reply with one shell command and nothing else, no Markdown.
To see a picture, reply with LOOK and its path, for example: LOOK /input/initial-00.png
Reply DONE once `avb submit` has succeeded, or once every frame is committed."""


def simple_agent(model, instruction, shell):
    """The agent for a model without one: at most 64 replies, as in the paper. Each is a command or a look at a picture."""
    import litellm  # Harbor brings it. It knows most providers and every server that speaks the OpenAI protocol

    messages = [{"role": "system", "content": RULE}, {"role": "user", "content": instruction}]
    for _ in range(64):
        reply = litellm.completion(model=model, messages=messages, num_retries=5)  # for a lost connection
        reply = (reply.choices[0].message.content or "").strip()
        if reply == "DONE":
            return
        if reply.startswith("LOOK "):
            try:
                path = reply[5:].strip()
                kind = mimetypes.guess_type(path)[0] or "image/png"
                picture = base64.b64encode(shell.read(path)).decode()
                answer = [{"type": "image_url", "image_url": {"url": f"data:{kind};base64,{picture}"}}]
            except (OSError, RuntimeError) as error:
                answer = f"This picture cannot be read: {error}"
        else:
            answer = shell(reply)
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": answer}]


class FileAgent(BaseAgent):
    """Runs agent(instruction, shell) of your file on this computer, in a thread, so it may block. No file: simple_agent."""

    def __init__(self, *args, file=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.file = file and pathlib.Path(file)
        self.name = lambda: self.file.stem if self.file else "simple-agent"

    @staticmethod
    def name():
        return "simple-agent"

    def version(self):
        return "1"

    async def setup(self, environment):
        pass

    async def run(self, instruction, environment, context):
        loop = asyncio.get_running_loop()
        done, shell = loop.create_future(), Shell(environment, loop, self.logs_dir / "commands.jsonl")

        def finish(error):
            if not done.done():
                done.set_exception(error) if error else done.set_result(None)

        def work():
            error = None
            try:
                if self.file:
                    load_agent(self.file)(instruction, shell)
                else:
                    simple_agent(self.model_name, instruction, shell)
            except Exception as problem:
                error = problem
            if not loop.is_closed():
                loop.call_soon_threadsafe(finish, error)

        threading.Thread(target=work, daemon=True).start()
        try:
            await done
        finally:
            shell.over = True


def load_agent(file):
    if not file.is_file():
        sys.exit(f"There is no file {file}.")
    sys.path.insert(0, str(file.parent))
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, "agent", None)
    if not inspect.isfunction(function) or inspect.iscoroutinefunction(function):
        raise TypeError(f"{file} needs a function agent(instruction, shell), without async.")
    return function


def ready():
    def works(*command):
        return shutil.which("docker") and subprocess.run(["docker", *command], capture_output=True).returncode == 0

    if not works("info"):
        sys.exit("Docker does not answer. Is it installed and running, and may you use it?")
    if not works("compose", "version"):
        sys.exit("The Docker Compose plugin is missing.")
    if not works("buildx", "version"):
        print("The Docker buildx plugin is missing. The first run on a machine needs it.", flush=True)


def answers(model):
    """A wrong key, name or address shows now, not after the containers are built."""
    import litellm

    litellm.suppress_debug_info = True
    try:
        litellm.completion(model=model, messages=[{"role": "user", "content": "Reply with OK."}], timeout=120)
    except Exception as error:
        sys.exit(f"The model {model} does not answer. {type(error).__name__}: {' '.join(str(error).split())[:500]}")


def sign_in(agent, model):
    """The options for Codex and Claude Code, so that the name of the agent is enough."""
    options = []
    if agent == "codex":
        login = pathlib.Path(os.environ.get("CODEX_HOME") or pathlib.Path.home() / ".codex") / "auth.json"
        if os.environ.get("OPENAI_API_KEY"):
            print("Codex uses OPENAI_API_KEY.")
        elif login.is_file():
            print("Codex uses your login.")
            os.environ["CODEX_AUTH_JSON_PATH"] = str(login)
            if (read_json(login) or {}).get("tokens"):  # a subscription, which has its own hosts
                options = ["--allow-agent-host", "chatgpt.com", "--allow-agent-host", "auth.openai.com"]
        else:
            sys.exit("Codex has no login. Run `codex login`, or set OPENAI_API_KEY.")
        model = model or "gpt-6.3-astra"  # as in the paper
    elif agent == "claude-code":
        if not any(map(os.environ.get, ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"))):
            sys.exit(
                "Claude Code has no login. Run `claude setup-token` and set CLAUDE_CODE_OAUTH_TOKEN to what it prints, "
                "or set ANTHROPIC_API_KEY."
            )
    if model and "/" not in model:
        model = {"codex": "openai/", "claude-code": "anthropic/"}.get(agent, "") + model
    return [*(["-m", model] if model else []), *options]


def finished(job):
    """Folders of the samples that are done. Stopped ones are not: Harbor runs them again on resume."""
    trials = {p.parent: read_json(p) or {} for p in job.glob("*/result.json")}
    return {t for t, r in trials.items() if (r.get("exception_info") or {}).get("exception_type") != "CancelledError"}


def tell(trial, count, total):
    result, score = read_json(trial / "result.json") or {}, read_json(trial / "verifier/score.json")
    line = f"[{count}/{total}] {input_name(trial, result)}: "
    line += (
        "no score" if not score else f"{score['metric']} {score['value']:.4f}" if score["valid"] else "no valid answer"
    )
    if error := result.get("exception_info"):
        line += f". {error['exception_type']}: {' '.join(error['exception_message'].split())[:300]}"
    print(line, flush=True)


def harbor(arguments, job, total):
    """Run Harbor, tell about each finished sample, and try again if the machine was too busy to start."""
    ready()
    log = job.parent / (job.name + ".log")
    log.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        shutil.copyfile(__file__, pathlib.Path(folder) / "code_vision_bench.py")  # Harbor imports FileAgent from here
        paths = [folder, os.getcwd(), os.environ.get("PYTHONPATH")]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths)), "COLUMNS": "200"}
        print(f"Running {total} samples. The first run also builds the containers. Details: {log}", flush=True)
        for attempt in range(6):
            seen = finished(job)
            with open(log, "w", encoding="utf-8") as out:
                command = [sys.executable, "-m", "harbor.cli.main", *arguments]
                # Its own session, so that Ctrl-C reaches it once, from here, and it can remove its containers
                process = subprocess.Popen(
                    command, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True
                )
                try:
                    running = True
                    while running:
                        running = process.poll() is None
                        for trial in sorted(finished(job) - seen):
                            seen.add(trial)
                            tell(trial, len(seen), total)
                        time.sleep(1 if running else 0)
                except KeyboardInterrupt:
                    print("\nStopping. This removes the containers and can take a minute.", flush=True)
                    process.send_signal(signal.SIGINT)
                    process.wait()
                    sys.exit(f"To go on: uv run bench.py resume {shlex.quote(str(job))}")
            text = log.read_text(encoding="utf-8", errors="replace")
            if process.returncode == 0:
                return
            if BUSY not in text or attempt == 5:
                sys.exit(f"{text[-3000:]}\nHarbor stopped with an error. To go on: uv run bench.py resume {job}")
            print("The machine is too busy for Harbor's network test. Trying again in 20 seconds.", flush=True)
            time.sleep(20)


def check(job):
    scores = [s for t in finished(job) if (s := read_json(t / "verifier/score.json"))]
    best = {"success_AUC": 20 / 21}
    good = [
        s for s in scores if s["valid"] and abs(s["value"] - best.get(s["metric"], float(s["higher_is_better"]))) < 1e-3
    ]
    if len(good) == SIZES["oracle"]:
        print("\nReady: all nine known answers got the expected score.")
        return 0
    print(f"\nNot ready: {len(good)} of 9 known answers got the expected score.")
    return 1


def main():
    parser = argparse.ArgumentParser(
        usage="uv run bench.py check | MODEL | AGENT [MODEL] | resume JOB | report JOB [JOB ...]",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("what", help=argparse.SUPPRESS)
    parser.add_argument("rest", nargs="*", help=argparse.SUPPRESS)
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--sample", dest="size", action="store_const", const="sample", default="quick", help=argparse.SUPPRESS
    )
    size.add_argument("--all", dest="size", action="store_const", const="full", help=argparse.SUPPRESS)
    parser.add_argument("--json", type=pathlib.Path, help=argparse.SUPPRESS)
    args, extra = parser.parse_known_args()
    folders = [pathlib.Path(p) for p in args.rest]
    if args.what in ("report", "resume"):
        if not folders:
            parser.error(f"{args.what} needs the folder of a job")
        if args.what == "resume":
            total = (read_json(folders[0] / "result.json") or {}).get("n_total_trials", "?")
            harbor(["job", "resume", "-p", str(folders[0]), *extra], folders[0], total)
        sys.exit(report(folders, args.json))
    if len(args.rest) > 1:
        parser.error("give one agent and at most one model")
    own, size = args.what.endswith(".py"), "oracle" if args.what == "check" else args.size
    arguments = ["run", "-c", f"{CONFIGS}{size}.yaml"]
    if own:
        load_agent(file := pathlib.Path(args.what).resolve())
        arguments += ["-a", "code_vision_bench:FileAgent", "--ak", f"file={file}"]
    elif "/" in args.what and ":" not in args.what.split("/")[0]:  # a model, not an agent
        answers(args.what)
        arguments += ["-a", "code_vision_bench:FileAgent", "-m", args.what]
    elif size != "oracle":
        arguments += ["-a", args.what, *sign_in(args.what, *(args.rest or [None]))]
    if own and args.rest:
        arguments += ["-m", args.rest[0]]
    label = re.sub(r"\W+", "-", pathlib.Path(args.what).stem if own else args.what)
    job = pathlib.Path("jobs", f"{label}-{size}-{time.strftime('%m%d-%H%M%S')}")
    harbor([*arguments, "--job-name", job.name, "-o", "jobs", *extra], job, SIZES[size])
    sys.exit(check(job) if size == "oracle" else report([job], args.json))


if __name__ == "__main__":
    main()
