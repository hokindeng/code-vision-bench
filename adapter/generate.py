#!/usr/bin/env python3
"""Write the 303 Harbor tasks, registry.json and configs/ from manifest.jsonl. Python standard library only.

    python adapter/generate.py                 write them into the repository
    python adapter/generate.py --check         fail if the repository differs from a fresh build
    python adapter/generate.py --base-url http://172.17.0.1:8000 --out DIR
                                               tasks that read the data from your own server, outside the repository

The same manifest and templates always give the same bytes.
"""

import argparse
import ast
import filecmp
import fnmatch
import json
import os
import pathlib
import re
import shutil
import sys
import tempfile
import urllib.parse

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATES = HERE / "templates"
PACKAGE = ROOT / "src/code_vision/bench"
# The published tasks carry the scorer under its first name, and their bytes must not change. So the folder keeps that
# name, and a line that names a package of this repository is written as it was. Imports inside the scorer are relative.
TASK_PACKAGE = "agent_video_bench"
TASK_LINES = {
    "common.py": (
        "from code_vision.sandbox import executor_linux, executor, store, contracts",
        "from code_vision import executor_linux, executor, store, contracts",
    )
}
BASE_URL = "https://huggingface.co/datasets/Omni-Reason/code-vision/resolve/v1.0"
REPO = "hokindeng/code-vision-bench@v1.0"
WRITTEN = "# Written by adapter/generate.py. Do not edit.\n"

TASKS = {  # in the order of the paper: (description of the dataset, sentence for one input)
    "segmentation": (
        "Mask the object that a sentence describes, in every frame",
        "Mask the object that a sentence describes",
    ),
    "single-object-tracking": (
        "Follow one given object with a box, frame by frame",
        "Follow one given object with a box, frame by frame,",
    ),
    "multi-object-tracking": (
        "Follow every person with a box and a fixed identity, frame by frame",
        "Follow every person with a box and a fixed identity, frame by frame,",
    ),
    "point-tracking": (
        "Follow given points and say when each is hidden",
        "Follow given points and say when each is hidden",
    ),
    "optical-flow": (
        "Give the motion of every pixel between neighbouring frames",
        "Give the motion of every pixel between neighbouring frames",
    ),
    "depth": (
        "Give the distance to the camera in metres for every pixel",
        "Give the distance to the camera in metres for every pixel",
    ),
    "camera-trajectory": (
        "Give the position and direction of the camera for every frame",
        "Give the position and direction of the camera",
    ),
    "repetition-counting": ("Count how often an action is repeated", "Count how often an action is repeated"),
    "moment-retrieval": ("Find the moments that a sentence describes", "Find the moments that a sentence describes"),
}
AGENT_LIB = ("__init__", "common", "tasks")
VERIFIER_LIB = AGENT_LIB + ("protocol_settings", "protocol_metrics", "references", "reference_lock")
RENDERED = {"Dockerfile", "task.toml", "instruction.md", "solve.sh"}
# Where programs can be installed from before the agent starts. Harbor opens these again when the agent's phase is over,
# so no host may be here that leads to reference answers. GitHub serves those of LaSOT and QVHighlights. pypi.org,
# files.pythonhosted.org and deb.debian.org share a delivery network with it: a request to them that names GitHub inside
# the encrypted part gets GitHub's file (seen on 2026-12-28).
SETUP_HOSTS = ("registry.npmjs.org", "downloads.claude.ai")
HEALTHCHECK = """[environment.healthcheck]
command = "python /opt/cv/prepare.py"
timeout_sec = 900.0
retries = 1
"""
FALLBACK_HEADER = '''"""The paper's answer for an attempt without a valid submission. Copied from evaluation.py by the generator."""
from pathlib import Path

import numpy as np

from agent_video_bench.common import Invalid, tree_manifest, write_json
from agent_video_bench.tasks import validate_prediction


'''


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1) + "\n"


def sample_json(row):
    """What the verifier knows about the input."""
    return dump(
        {
            **{
                k: row[k]
                for k in (
                    "name",
                    "task",
                    "task_id",
                    "input_id",
                    "metric",
                    "higher_is_better",
                    "online",
                    "width",
                    "height",
                    "timestamps_s",
                    "inputs",
                )
            },
            "frame_count": row["frames"],
        }
    )


def fallback_source():
    text = (PACKAGE / "evaluation.py").read_text(encoding="utf-8")
    function = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == "fixed_fallback")
    return FALLBACK_HEADER + ast.get_source_segment(text, function) + "\n"


class Builder:
    def __init__(self, out, base_url):
        self.out, self.base_url = out, base_url.rstrip("/")
        self.fallback = fallback_source()

    def tokens(self, row):
        size = f"{row['frames']:,} frames at {row['width']}x{row['height']}"
        values = {
            "NAME": row["name"],
            "TASK": row["task"],
            "INPUT_ID": row["input_id"],
            "METRIC": row["metric"],
            "SOURCE_DATASET": row["source_dataset"],
            "DESCRIPTION": json.dumps(f"{TASKS[row['task']][1]} in a {row['source_dataset']} video of {size}.")[1:-1],
            "ARTIFACTS": '[{ source = "/stream/commits.jsonl", service = "stream" }]'
            if row["online"]
            else '[{ source = "/submission", service = "desk" }]',
            "SETUP_HOSTS": json.dumps(SETUP_HOSTS),
            "ALLOWED_HOSTS": '["stream"]' if row["online"] else '["desk"]',
            "HEALTHCHECK": HEALTHCHECK if row["online"] or row["media"] == "video" else "",
            "PREPARE": "" if row["media"] == "video" else "&& python /opt/cv/prepare.py",
            "CARD": json.dumps({"task": row["card"]}, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        }
        for kind in ("input", "label"):
            values[kind.upper() + "_URL"] = self.base_url + "/" + urllib.parse.quote(row[kind + "_file"])
            values[kind.upper() + "_SHA256"] = row[kind + "_sha256"]
        torch = TEMPLATES / "verifier/torch.dockerfile"
        values["DEPTH_LAYER"] = torch.read_text(encoding="utf-8").strip() if row["task"] == "depth" else ""
        return values

    def copy(self, source, target, tokens):
        """Byte for byte, except the four kinds of file with tokens."""
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.name in RENDERED:

            def value(match):
                if match[1] not in tokens:
                    raise SystemExit(f"{source}: unknown token {match[0]}")
                return tokens[match[1]]

            text = re.sub(r"\{\{(\w+)\}\}", value, source.read_text(encoding="utf-8"))
            self.write(target, re.sub(r"\n{3,}", "\n\n", text).rstrip("\n") + "\n")
        else:
            shutil.copyfile(source, target)
        target.chmod(0o755 if target.suffix == ".sh" else 0o644)

    @staticmethod
    def write(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")

    def library(self, folder, modules):
        for name in modules:
            source, target = PACKAGE / (name + ".py"), folder / TASK_PACKAGE / (name + ".py")
            self.copy(source, target, {})
            if source.name in TASK_LINES:
                here, there = TASK_LINES[source.name]
                text = source.read_text(encoding="utf-8")
                if text.count(here) != 1:
                    raise SystemExit(f"{source}: expected this line once: {here}")
                self.write(target, text.replace(here, there))

    def verifier(self, tests):
        """The scorer without its two input files. replay.py runs the same folder on the host."""
        for name in ("score.py", "commits.py"):
            self.copy(TEMPLATES / "verifier" / name, tests / name, {})
        self.library(tests / "lib", VERIFIER_LIB)
        self.write(tests / "lib" / TASK_PACKAGE / "fallback.py", self.fallback)

    def task(self, row):
        task, tokens = self.out / "tasks" / row["name"], self.tokens(row)
        mode = TEMPLATES / ("online" if row["online"] else "offline")
        environment, tests, solution = task / "environment", task / "tests", task / "solution"
        files = [
            (TEMPLATES / "task.toml", task),
            (mode / "instruction.md", task),
            *((mode / n, environment) for n in ("Dockerfile", "docker-compose.yaml", "avb.py", "prepare.py")),
            *((TEMPLATES / "verifier" / n, tests) for n in ("Dockerfile", "test.sh")),
            (TEMPLATES / "fetch.py", tests),
            *((mode / n, solution) for n in ("solve.sh", "oracle.py")),
            (TEMPLATES / "solution/perfect.py", solution),
            (TEMPLATES / "fetch.py", solution),
        ]
        helper = "stream" if row["online"] else "desk"  # the second container: it takes what the agent hands in
        files += [
            *((mode / helper / n, environment / helper) for n in ("Dockerfile", "server.py")),
            (TEMPLATES / "gate.py", environment / helper),
        ]
        if row["online"]:
            files.append((mode / "native_stream.py", environment))
        input_side = environment / "stream" if row["online"] else environment
        files.append((TEMPLATES / "fetch.py", input_side))
        for source, folder in files:
            self.copy(source, folder / source.name, tokens)
        self.library(input_side / "lib", AGENT_LIB)
        self.verifier(tests)
        self.write(
            environment / "config.json",
            dump(
                {
                    k: row[k]
                    for k in ("name", "task", "task_id", "input_id", "online", "media", "frames", "frames_exact")
                }
            ),
        )
        self.write(tests / "sample.json", sample_json(row))

    def registry(self, rows):
        self.write(
            self.out / "registry.json",
            json.dumps(
                [
                    {
                        "name": task,
                        "version": "1.0",
                        "description": f"{TASKS[task][0]}. {len(group)} inputs from {group[0]['source_dataset']}.",
                        "tasks": [{"name": r["name"], "path": "tasks/" + r["name"]} for r in group],
                    }
                    for task, group in rows.items()
                ],
                indent=1,
                ensure_ascii=False,
            )
            + "\n",
        )

    def configs(self, rows, source, oracle_hosts):
        shortest = {
            task: [min(group, key=lambda r: (r["frames"], r["input_id"]))["name"]] for task, group in rows.items()
        }
        quick = {t: n for t, n in shortest.items() if t in ("repetition-counting", "moment-retrieval")}
        agent = f"agents:\n  - name: oracle\n    extra_allowed_hosts: {json.dumps(oracle_hosts)}\n"
        for name, comment, picks, extra in (
            ("oracle", "Known answers on one input per task. No model is called.", shortest, agent),
            ("quick", "Two inputs, the shortest of the two tasks with the shortest sessions in the paper.", quick, ""),
            ("sample", "One input per task, the one with the fewest frames.", shortest, ""),
            ("full", "All inputs of the paper.", dict.fromkeys(rows), ""),
        ):
            if not picks:
                continue
            text = f"{WRITTEN}# {comment}\nn_concurrent_trials: 2\n{extra}datasets:\n"
            for task, names in picks.items():
                text += f"  - {source}\n    name: {task}\n"
                if names:
                    text += "    task_names: " + json.dumps(names) + "\n"
            self.write(self.out / "configs" / (name + ".yaml"), text)


def load(manifest, only):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", row["name"])
            or row["name"] != f"{row['task']}__{row['input_id']}"
        ):
            raise SystemExit(f"invalid name in the manifest: {row['name']}")
    if only:
        rows = [r for r in rows if any(fnmatch.fnmatchcase(r["name"], g) for g in only)]
    if not rows:
        raise SystemExit("No input selected.")
    rows.sort(key=lambda r: r["name"])
    return {task: group for task in TASKS if (group := [r for r in rows if r["task"] == task])}


def generate(manifest, out, base_url=BASE_URL, repo=REPO, only=None):
    rows = load(manifest, only)
    old = out / "tasks"
    if old.exists():
        strange = [p.name for p in old.iterdir() if not (p / "task.toml").is_file()]
        if strange:
            raise SystemExit(f"{old} holds something this program did not write: {strange[:3]}")
        shutil.rmtree(old)
    builder = Builder(out, base_url)
    for group in rows.values():
        for row in group:
            builder.task(row)
    builder.registry(rows)
    local = base_url != BASE_URL
    hosts = [urllib.parse.urlsplit(base_url).hostname] if local else ["huggingface.co", "*.hf.co"]
    builder.configs(rows, "registry_path: registry.json" if local else "repo: " + repo, hosts)
    return sum(map(len, rows.values()))


def files_of(root):
    found = {}
    for part in ("tasks", "configs", "registry.json"):
        path = root / part
        for p in [path] if path.is_file() else path.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts:
                found[p.relative_to(root).as_posix()] = p
    return found


def differences(fresh, present):
    a, b = files_of(fresh), files_of(present)
    return sorted(
        [f"missing    {n}" for n in a.keys() - b.keys()]
        + [f"unexpected {n}" for n in b.keys() - a.keys()]
        + [
            f"different  {n}"
            for n in a.keys() & b.keys()
            if not filecmp.cmp(a[n], b[n], shallow=False) or os.access(a[n], os.X_OK) != os.access(b[n], os.X_OK)
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=pathlib.Path, default=HERE / "manifest.jsonl")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--repo-source", default=REPO, metavar="ORG/NAME@TAG")
    parser.add_argument("--only", action="append", metavar="GLOB", help="name of the inputs to write; may be repeated")
    parser.add_argument("--check", action="store_true", help="compare with --out and write nothing there")
    args = parser.parse_args()
    if not args.manifest.is_file():
        parser.error(f"{args.manifest} does not exist. Make it with adapter/build_manifest.py.")
    out = args.out.resolve()
    if args.check:
        with tempfile.TemporaryDirectory() as folder:
            generate(args.manifest, pathlib.Path(folder), args.base_url, args.repo_source, args.only)
            found = differences(pathlib.Path(folder), out)
        print("\n".join(found[:50]) if found else "The tasks are up to date.")
        if len(found) > 50:
            print(f"and {len(found) - 50} more")
        sys.exit(bool(found))
    if (args.base_url != BASE_URL or args.only) and (out == ROOT or ROOT in out.parents):
        parser.error("--base-url and --only need an --out folder outside the repository")
    print(f"{generate(args.manifest, out, args.base_url, args.repo_source, args.only)} tasks in {out / 'tasks'}")


if __name__ == "__main__":
    main()
