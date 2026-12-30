#!/usr/bin/env python3
"""Write manifest.jsonl, the one input of generate.py, from a local copy of the dataset.

    python adapter/build_manifest.py --data-dir DATASET --out adapter/manifest.jsonl

DATASET holds bench-manifest.jsonl, inputs/ and labels/. Every archive is checked against its size and
sha256. Nothing is written if one is missing or different. No label is opened.
"""

import argparse
import hashlib
import json
import pathlib
import sys
import tarfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from code_vision.bench.tasks import TASKS  # noqa: E402

SOURCE = {  # task folder: (task id, dataset)
    "segmentation": ("V01", "Ref-DAVIS17"),
    "single-object-tracking": ("V02", "LaSOT"),
    "multi-object-tracking": ("V03", "DanceTrack"),
    "point-tracking": ("V04", "TAP-Vid"),
    "optical-flow": ("V05", "Sintel"),
    "depth": ("V06", "Bonn"),
    "camera-trajectory": ("V07", "TUM RGB-D"),
    "repetition-counting": ("V08", "RepCount-A"),
    "moment-retrieval": ("V09", "QVHighlights"),
}
CARD_KEYS = {"id", "task_id", "benchmark", "inputs", "frame_count", "temporal_access", "output_contract", "coordinates"}


def card(public):
    """The question of the paper's prompt: Sample.task_card() with the paths of the container."""
    frames = public["frames"]
    online = public["temporal_access"] == "causal"
    shown = frames[:1] if online else frames
    out = {k: v for k, v in public.items() if k != "frames"}
    if online:
        out["current_frame"] = 0
    out["input_manifest"] = {
        "path": "/task/input.json",
        "frames": "Complete permitted frame records with index, path, sha256, timestamp_s, width, height; paths are relative to /task.",
        "available_frame_count": len(shown),
        "first_frame": shown[0],
        "last_frame": shown[-1],
        "all_protocol_frames_available_to_code": not online,
    }
    return out


def read_input_json(archive, expected):
    with tarfile.open(archive, "r:") as tar:
        member = tar.next()
        if member is None or member.name != "input.json":
            raise ValueError("input.json must be the first member")
        data = tar.extractfile(member).read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("input.json differs from input_json_sha256")
    return json.loads(data)


def file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def convert(row, public):
    task, input_id = row["task"], row["input_id"]
    task_id, dataset = SOURCE[task]
    contract, frames = TASKS[task_id], public["frames"]
    if set(public) != CARD_KEYS | {"frames"}:
        raise ValueError(f"unexpected keys in input.json: {sorted(set(public) ^ (CARD_KEYS | {'frames'}))}")
    if (public["id"], public["task_id"], public["temporal_access"]) != (input_id, task_id, contract.temporal_access):
        raise ValueError("input.json belongs to another input")
    if row["online"] != (contract.temporal_access == "causal") or row["media"] not in ("frames", "video"):
        raise ValueError("wrong online or media value")
    if public["output_contract"] != contract.output_help:
        raise ValueError("the output format is not the one in tasks.py")
    if not len(frames) == public["frame_count"] == row["frames"] or [f["index"] for f in frames] != list(
        range(len(frames))
    ):
        raise ValueError("wrong number or order of frames")
    if {(f["width"], f["height"]) for f in frames} != {(row["width"], row["height"])}:
        raise ValueError("frames of more than one size")
    return {
        "name": f"{task}__{input_id}",
        "task": task,
        "task_id": task_id,
        "input_id": input_id,
        "split": row["split"],
        "source_dataset": dataset,
        "online": row["online"],
        "media": row["media"],
        "frames": row["frames"],
        "width": row["width"],
        "height": row["height"],
        "metric": contract.metric,
        "higher_is_better": contract.higher_is_better,
        **{
            k: row[k]
            for k in (
                "input_file",
                "input_bytes",
                "input_sha256",
                "input_json_sha256",
                "frames_exact",
                "label_file",
                "label_bytes",
                "label_sha256",
            )
        },
        "inputs": public["inputs"],
        "timestamps_s": [f["timestamp_s"] for f in frames] if task_id == "V07" else None,
        "card": card(public),
    }


def build(data_dir):
    source = data_dir / "bench-manifest.jsonl"
    if not source.is_file():
        sys.exit(f"{source} does not exist. The dataset folder is not complete.")
    rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    out, problems = [], []
    for row in rows:
        good = True
        for kind in ("input", "label"):
            path = data_dir / row[kind + "_file"]
            if not path.is_file():
                problems.append(f"missing    {row[kind + '_file']}")
            elif path.stat().st_size != row[kind + "_bytes"] or file_sha256(path) != row[kind + "_sha256"]:
                problems.append(f"different  {row[kind + '_file']}")
            else:
                continue
            good = False
        if good:
            try:
                out.append(convert(row, read_input_json(data_dir / row["input_file"], row["input_json_sha256"])))
            except (ValueError, KeyError, tarfile.TarError) as error:
                problems.append(f"invalid    {row['input_file']}: {error}")
    names = [r["name"] for r in out]
    if len(set(names)) != len(names):
        problems.append("two rows describe the same input")
    if problems or not out:
        sys.exit("\n".join(problems) + f"\n{len(problems)} problems in {len(rows)} inputs. No manifest was written.")
    return sorted(out, key=lambda r: r["name"])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    rows = build(args.data_dir)
    args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8", newline="\n")
    print(
        f"{len(rows)} inputs in {args.out}. Inputs {sum(r['input_bytes'] for r in rows) / 1e9:.1f} GB, "
        f"labels {sum(r['label_bytes'] for r in rows) / 1e9:.1f} GB"
    )


if __name__ == "__main__":
    main()
