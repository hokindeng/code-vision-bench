#!/usr/bin/env python3
"""Run the verifier of the Harbor tasks on this computer, without Docker, on answers that already exist.

    python adapter/replay.py predictions --data-dir DATASET [--task depth]
        Score the published predictions of agent and specialist again and compare with scores.jsonl.
    python adapter/replay.py oracle --data-dir DATASET --out adapter/oracle-values.csv
        Score the reference answer of every input. This is the best value the metric can give.

DATASET is a local copy with bench-manifest.jsonl, inputs/ and labels/, and for `predictions` also
predictions/ and scores.jsonl. Nothing is downloaded except the evaluator sources, and no model is called.
Each answer goes through the same score.py as in a task. Finished work is kept in --work and not repeated
as long as the verifier and the files stay the same. The exit code is 0 only if every score was compared
and is equal.

Needs the packages of templates/verifier/Dockerfile, CPU torch for depth, and zstandard.
"""

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import json
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "templates/solution"))
import generate  # noqa: E402
import report  # noqa: E402
from build_manifest import SOURCE, convert, read_input_json  # noqa: E402

TOLERANCE = 1e-9
TASK_IDS_WITH_REFERENCES = ["V01", "V03", "V04", "V06", "V07", "V09"]


def need(condition, message):
    if not condition:
        sys.exit("replay stopped: " + message)


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def stamp(path):
    """Changes when the archive is replaced."""
    stat = path.stat()
    return f"{stat.st_size}-{stat.st_mtime_ns}"


def close(a, b):
    return abs(a - b) <= TOLERANCE * max(1.0, abs(b))


class Replay:
    def __init__(self, args):
        self.data, self.work, self.args = args.data_dir.resolve(), args.work.resolve(), args
        source = self.data / "bench-manifest.jsonl"
        need(source.is_file(), f"{source} does not exist. The labels and the input list of the dataset are needed.")
        rows = [r for r in read_lines(source) if args.task in (None, r["task"])]
        need(rows, "no input selected")
        lost = [r[k] for r in rows for k in ("input_file", "label_file") if not (self.data / r[k]).is_file()]
        need(not lost, f"{len(lost)} input or label archives are missing, for example {lost[:3]}")
        self.rows = {r["input_id"]: r for r in rows}
        self.work.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.tests = self.work / "tests"
        generate.Builder(self.work, generate.BASE_URL).verifier(self.tests)
        self.verifier = hashlib.sha256(
            b"".join(
                p.relative_to(self.tests).as_posix().encode() + p.read_bytes() for p in sorted(self.tests.rglob("*.py"))
            )
        ).hexdigest()
        self.references = self.work / "references"
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); "
                f"from {generate.TASK_PACKAGE}.references import fetch_references as f; f(sys.argv[2], sys.argv[3].split(','))",
                str(self.tests / "lib"),
                str(self.references),
                ",".join(TASK_IDS_WITH_REFERENCES),
            ],
            check=True,
        )

    def open(self, input_id, folder):
        """Labels unpacked, sample.json written. Returns (row of the manifest, input.json)."""
        raw = self.rows[input_id]
        public = read_input_json(self.data / raw["input_file"], raw["input_json_sha256"])
        row = convert(raw, public)
        with tarfile.open(self.data / raw["label_file"], "r:*") as tar:
            tar.extractall(folder / "labels", filter="data")
        (folder / "sample.json").write_text(generate.sample_json(row), encoding="utf-8")
        return row, public

    def score(self, folder, row, answer):
        """One run of score.py. `answer` is a folder with prediction.json, or None for no submission."""
        out = pathlib.Path(tempfile.mkdtemp(dir=folder))
        submission = answer or out
        if row["online"]:
            log = (
                commit_log(json.loads((answer / "prediction.json").read_text(encoding="utf-8")), row) if answer else ""
            )
            (out / "commits.jsonl").write_text(log, encoding="utf-8")
        elif answer is not None:
            (answer / "SUBMITTED").touch()
        run = subprocess.run(
            [
                sys.executable,
                "-B",
                str(self.tests / "score.py"),
                "--sample",
                str(folder / "sample.json"),
                "--labels",
                str(folder / "labels"),
                "--references",
                str(self.references),
                "--submission",
                str(submission),
                "--commits",
                str(out / "commits.jsonl"),
                "--out",
                str(out),
            ],
            capture_output=True,
            text=True,
        )
        if run.returncode:
            raise RuntimeError(f"score.py failed on {row['name']}:\n{run.stderr[-2000:]}")
        return json.loads((out / "score.json").read_text(encoding="utf-8"))

    def each(self, input_ids, one):
        """Call one(input_id, folder) for every input, each in its own temporary folder."""

        def run(input_id):
            with tempfile.TemporaryDirectory(dir=self.work, prefix="input-") as folder:
                return one(input_id, pathlib.Path(folder))

        with concurrent.futures.ThreadPoolExecutor(self.args.jobs) as pool:
            waiting = [pool.submit(run, i) for i in input_ids]
            try:
                for done in concurrent.futures.as_completed(waiting):
                    done.result()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                raise

    def finished(self, name):
        """Results of earlier runs with the same verifier. Lines cut off by an interruption are ignored."""
        path, out = self.work / name, {}
        for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row["verifier"] == self.verifier:
                out[row["key"], row["files"]] = row
        return out

    def keep(self, name, row):
        with self.lock, open(self.work / name, "a", encoding="utf-8") as f:
            f.write(json.dumps({**row, "verifier": self.verifier}) + "\n")


def commit_log(prediction, row):
    """The log the frame server would have written for this answer."""
    if row["task_id"] == "V02":
        frames = [{"box": b["box"]} for b in prediction["boxes"]]
    else:
        frames = [{"detections": []} for _ in range(row["frames"])]
        for d in prediction["detections"]:
            frames[d["frame"]]["detections"].append({k: d[k] for k in ("id", "box", "score")})
    return "".join(json.dumps({"frame": i, "prediction": p}) + "\n" for i, p in enumerate(frames))


def unpack_prediction(archive, folder):
    import zstandard

    folder.mkdir()
    with (
        open(archive, "rb") as f,
        zstandard.ZstdDecompressor().stream_reader(f) as stream,
        tarfile.open(fileobj=stream, mode="r|") as tar,
    ):
        tar.extractall(folder, filter="data")
    return folder


def leaves(value, path=""):
    """Every number in a nested value, with its place."""
    if isinstance(value, dict):
        value = value.items()
    elif isinstance(value, list):
        value = enumerate(value)
    else:
        return {path: float(value)} if isinstance(value, (int, float)) else {}
    return {k: v for name, inner in value for k, v in leaves(inner, f"{path}/{name}").items()}


def compare(published, score):
    """What differs from the published row, as text."""
    out = []
    if score["valid"] == published["fallback"]:
        out.append(
            f"valid is {score['valid']} ({score['reason']}), but the published score has fallback {published['fallback']}"
        )
    if not close(score["value"], published["value"]):
        out.append(f"{published['metric']} {score['value']!r}, published {published['value']!r}")
    for part in ("auxiliary", "statistics"):
        ours, theirs = leaves(score[part]), leaves(json.loads(published[part]))
        wrong = [
            k
            for k in sorted(ours.keys() | theirs.keys())
            if k not in ours or k not in theirs or not close(ours[k], theirs[k])
        ]
        if wrong:
            out.append(
                f"{len(wrong)} numbers in {part} differ, first {wrong[0]}: {ours.get(wrong[0])!r}, published {theirs.get(wrong[0])!r}"
            )
    return "; ".join(out)


def predictions(replay):
    source = replay.data / "scores.jsonl"
    need(source.is_file(), f"{source} does not exist")
    rows = [r for r in read_lines(source) if replay.args.task in (None, r["task"])]
    unknown = {r["input_id"] for r in rows} - set(replay.rows)
    need(not unknown, f"{len(unknown)} scored inputs are not in bench-manifest.jsonl")
    done, groups, missing, results = replay.finished("predictions.jsonl"), collections.defaultdict(list), [], []
    for r in rows:
        key = f"{r['input_id']}/{r['system']}/{r['run']}"
        archive = (
            None
            if r["fallback"]
            else replay.data / "predictions" / r["system"] / r["task"] / f"{r['input_id']}__{r['run']}.tar.zst"
        )
        if archive and not archive.is_file():
            missing.append(archive.relative_to(replay.data).as_posix())
            continue
        files = replay.rows[r["input_id"]]["label_sha256"] + ("" if archive is None else " " + stamp(archive))
        if (key, files) in done:
            results.append((r, key, done[key, files]))
        else:
            groups[r["input_id"]].append((r, key, archive, files))
    print(
        f"{len(rows)} published scores: {len(results)} checked before, {sum(map(len, groups.values()))} to do, {len(missing)} without a file",
        flush=True,
    )

    def one(input_id, folder):
        row, _ = replay.open(input_id, folder)
        for n, (r, key, archive, files) in enumerate(groups[input_id]):
            answer = archive and unpack_prediction(archive, folder / f"answer-{n}")
            score = replay.score(folder, row, answer)
            result = {
                "key": key,
                "files": files,
                **{k: score[k] for k in ("value", "valid", "reason", "auxiliary", "statistics")},
            }
            replay.keep("predictions.jsonl", result)
            results.append((r, key, result))
            print(f"{len(results)}/{len(rows)} {key}: {score['value']:.6f} {compare(r, score) or 'equal'}", flush=True)
            if answer:
                shutil.rmtree(answer)

    replay.each(list(groups), one)

    different = [(key, text) for r, key, result in results if (text := compare(r, result))]
    wrong = len(different)
    largest = max((abs(result["value"] - r["value"]) for r, _, result in results), default=0)
    for key, text in different:
        print(f"DIFFERENT {key}: {text}")
    for name in missing:
        print(f"MISSING {name}")
    for system, column in (("agent", 3), ("specialist", 4)):
        for task, constants in report.TASKS.items():
            group = [
                result for r, _, result in results if (r["task"], r["system"], r["run"]) == (task, system, "primary")
            ]
            if len(group) == constants[2]:
                value = report.aggregate(task, group)
                same = round(value, 4) == constants[column]
                different += (
                    [] if same else [(f"{task}, {system}", f"all inputs together {value!r}, paper {constants[column]}")]
                )
                print(
                    f"{task}, {system}, first attempts: {value:.4f}, paper {constants[column]:.4f}{'' if same else ' DIFFERENT'}"
                )
    print(
        f"{len(rows)} published scores: {len(results) - wrong} equal, {wrong} different, {len(missing)} missing. "
        f"Largest difference {largest:.3g}"
    )
    return not different and not missing and len(results) == len(rows)


def oracle(replay):
    need(replay.args.out, "--out is needed")
    need(
        replay.args.task is None or not replay.args.out.exists(),
        "--task would replace a complete file; choose another --out",
    )
    from perfect import perfect

    done, results = replay.finished("oracle.jsonl"), {}
    waiting = [i for i, r in replay.rows.items() if (i, r["label_sha256"]) not in done]
    results.update({i: done[i, r["label_sha256"]] for i, r in replay.rows.items() if i not in set(waiting)})

    def one(input_id, folder):
        row, public = replay.open(input_id, folder)
        answer = folder / "answer"
        answer.mkdir()
        perfect(public, folder / "labels", answer)
        score = replay.score(folder, row, answer)
        need(score["valid"], f"{row['name']}: the reference answer was refused: {score['reason']}")
        result = {
            "key": input_id,
            "files": row["label_sha256"],
            **{k: row[k] for k in ("name", "metric")},
            "value": score["value"],
        }
        replay.keep("oracle.jsonl", result)
        results[input_id] = result
        print(f"{len(results)}/{len(replay.rows)} {row['name']}: {score['value']!r}", flush=True)

    replay.each(waiting, one)
    with open(replay.args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", "metric", "value"])
        writer.writerows(sorted([r["name"], r["metric"], repr(r["value"])] for r in results.values()))
    print(f"{len(results)} values in {replay.args.out}")
    return len(results) == len(replay.rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("predictions", "oracle"))
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--task", choices=list(SOURCE))
    parser.add_argument("--out", type=pathlib.Path, help="csv file, for oracle")
    parser.add_argument("--work", type=pathlib.Path, default=pathlib.Path("runs/replay"), help="default runs/replay")
    parser.add_argument("--jobs", type=int, default=1, help="inputs scored at the same time")
    args = parser.parse_args()
    sys.exit(not (predictions if args.mode == "predictions" else oracle)(Replay(args)))


if __name__ == "__main__":
    main()
