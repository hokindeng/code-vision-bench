#!/usr/bin/env python3
"""Score one submission with the paper's scorer and write reward.json and score.json.

An answer that is missing, incomplete or malformed is a result: valid 0, reward 0, and the metric of the
paper's fixed substitute answer. So is an answer that the scorer cannot handle while it can handle the substitute:
no answer can escape its score by breaking the scorer. If the substitute cannot be scored either, the verifier is
broken: the program fails and writes no reward, so that never looks like a zero.
"""
import argparse
import json
import pathlib
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "lib"))
sys.path.insert(0, str(HERE))
from agent_video_bench.common import canonical, load_json  # noqa: E402
from agent_video_bench.fallback import fixed_fallback  # noqa: E402
from agent_video_bench.protocol_metrics import AnnotationReader, ProtocolMetrics  # noqa: E402
from agent_video_bench.protocol_settings import settings_template  # noqa: E402
from agent_video_bench.tasks import validate_prediction  # noqa: E402

FALLBACK = {"kind": "fixed-v1", "depth_metres": 1.0}
# What a hostile or broken file can raise while it is checked. No label is open at that point.
BAD_FILE = (ValueError, LookupError, TypeError, AttributeError, ArithmeticError, EOFError, OSError, RecursionError)


def expand(sample):
    """The public manifest the scorer expects. The agent's copy is never used."""
    times = sample["timestamps_s"]
    return {"id": sample["input_id"], "task_id": sample["task_id"], "inputs": sample["inputs"], "frames": [
        {"index": i, "width": sample["width"], "height": sample["height"], "timestamp_s": times[i] if times else float(i)}
        for i in range(sample["frame_count"])]}


def renumber_people(prediction):
    """Map the track ids to 1, 2, ... in the same order. TrackEval does this too, but reads ids as floats
    and allocates memory up to the largest one, so a very large id would break it."""
    number = {old: new for new, old in enumerate(sorted({d["id"] for d in prediction["detections"]}), 1)}
    return {**prediction, "detections": [{**d, "id": number[d["id"]]} for d in prediction["detections"]]}


def find_problem(meta, public, args, scratch):
    """(folder with the answer or None, reason it does not count or None, frames committed or None)"""
    folder, committed = args.submission, None
    if meta["online"]:
        import commits
        prediction, committed = commits.to_prediction(args.commits, meta["task_id"], meta["frame_count"])
        if prediction is None:
            return None, f"incomplete stream: {committed} of {meta['frame_count']} frames committed", committed
        folder = scratch / "stream"
        folder.mkdir()
        (folder / "prediction.json").write_text(canonical(prediction), encoding="utf-8")
    elif not (folder / "SUBMITTED").is_file():
        return None, "not submitted", None
    try:
        checked = validate_prediction(public, folder)["prediction"]
    except BAD_FILE as error:
        return None, f"invalid submission: {error or type(error).__name__}"[:500], committed
    if meta["task_id"] == "V03":
        folder = scratch / "renumbered"
        folder.mkdir()
        (folder / "prediction.json").write_text(canonical(renumber_people(checked)), encoding="utf-8")
    return folder, None, committed


def evaluate(meta, args):
    public, task_id = expand(meta), meta["task_id"]
    record = load_json(args.labels / meta["input_id"] / "record.json")
    metrics = ProtocolMetrics(args.references, settings_template([task_id])["protocols"])
    with tempfile.TemporaryDirectory(prefix="score-") as scratch:
        scratch = pathlib.Path(scratch)
        folder, reason, committed = find_problem(meta, public, args, scratch)
        result = None
        if reason is None:
            try:
                result = metrics.score(public, folder, AnnotationReader(args.labels, record))
                json.dumps(result, allow_nan=False)
            except Exception as error:
                reason = f"the scorer failed on this answer: {type(error).__name__}: {error}"[:500]
        if reason is not None:
            fixed_fallback(public, scratch / "fallback", FALLBACK)
            result = metrics.score(public, scratch / "fallback", AnnotationReader(args.labels, record))
    value = result["value"]
    reward = 0.0 if reason is not None else value if meta["higher_is_better"] else 1 / (1 + value)
    return {"schema": "code-vision.score.v1", **{k: meta[k] for k in ("name", "task", "input_id", "metric", "higher_is_better")},
            "valid": reason is None, "reason": reason, "value": value, "reward": reward,
            "auxiliary": result["auxiliary"], "statistics": result["statistics"], "frames_committed": committed}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, default in (("sample", "/tests/sample.json"), ("labels", "/labels"), ("references", "/references"),
                          ("submission", "/submission"), ("commits", "/stream/commits.jsonl"), ("out", "/logs/verifier")):
        parser.add_argument("--" + name, type=pathlib.Path, default=pathlib.Path(default))
    args = parser.parse_args()
    score = evaluate(load_json(args.sample), args)
    args.out.mkdir(parents=True, exist_ok=True)
    reward = {"reward": score["reward"], "valid": int(score["valid"]), score["metric"]: score["value"]}
    for name, content in (("score.json", score), ("reward.json", reward)):
        (args.out / name).write_text(json.dumps(content, allow_nan=False, indent=1) + "\n", encoding="utf-8")
    print(f"{score['name']}: {score['metric']} {score['value']:.4f}, reward {score['reward']:.4f}"
          + (f", {score['reason']}" if score["reason"] else ""))


if __name__ == "__main__":
    main()
