#!/usr/bin/env python3
"""Write nine synthetic inputs in the layout of the dataset, to test the tasks without real data.

    python tests/adapter/make_fixture.py OUT

A bright square moves over a noisy background. The values say nothing about any model.
Needs numpy, pillow and opencv-python-headless.
"""

import gzip
import hashlib
import io
import json
import pathlib
import sys
import tarfile
import tempfile

import cv2
import numpy as np
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from code_vision.bench.common import canonical, digest  # noqa: E402
from code_vision.bench.protocol_settings import settings_template  # noqa: E402
from code_vision.bench.tasks import TASKS  # noqa: E402

W, H, SIDE = 64, 48, 12
FOLDERS = dict(
    zip(
        TASKS,
        (
            "segmentation",
            "single-object-tracking",
            "multi-object-tracking",
            "point-tracking",
            "optical-flow",
            "depth",
            "camera-trajectory",
            "repetition-counting",
            "moment-retrieval",
        ),
    )
)
COORDINATES = (
    "Zero-origin image pixels. x increases right, y increases down. Boxes are continuous xywh; "
    "no automatic clipping. Time is in seconds."
)
INTRINSICS = [[60.0, 0.0, 32.0], [0.0, 60.0, 24.0], [0.0, 0.0, 1.0]]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def npy(array):
    out = io.BytesIO()
    np.save(out, array, allow_pickle=False)
    return out.getvalue()


def corner(i):
    """Left upper corner of the square in frame i."""
    return 6 + 2 * i, 10 + i


def pictures(count):
    """RGB frames."""
    background = np.random.default_rng(7).integers(0, 90, (H, W, 3), dtype=np.uint8)
    frames = []
    for i in range(count):
        x, y = corner(i)
        frame = background.copy()
        frame[y : y + SIDE, x : x + SIDE] = (230, 180, 40)
        frames.append(frame)
    return frames


def encode(picture, extension):
    out = io.BytesIO()
    Image.fromarray(picture).save(
        out, **({"format": "PNG"} if extension == "png" else {"format": "JPEG", "quality": 95})
    )
    return out.getvalue()


def video(frames):
    """The mp4 and its frames as they come back from the decoder."""
    with tempfile.TemporaryDirectory() as folder:
        path = pathlib.Path(folder) / "video.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (W, H))
        if not writer.isOpened():
            raise SystemExit("OpenCV cannot write mp4 here")
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        reader, decoded = cv2.VideoCapture(str(path)), []
        while True:
            ok, frame = reader.read()
            if not ok:
                break
            decoded.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if len(decoded) != len(frames):
            raise SystemExit("the test video lost frames")
        return path.read_bytes(), decoded


def question_and_answer(task_id, count):
    """(inputs of input.json, fields of annotation.json, label files)"""
    squares = np.zeros((count, H, W), dtype=np.uint8)
    for i in range(count):
        x, y = corner(i)
        squares[i, y : y + SIDE, x : x + SIDE] = 1
    boxes = np.asarray([[*corner(i), SIDE, SIDE] for i in range(count)], dtype=np.float64)
    if task_id == "V01":
        void = np.zeros((H, W), dtype=bool)
        void[0, 0] = True
        files = {f"mask-{i:06d}.npy": npy(squares[i]) for i in range(count)}
        files.update({f"void-{i:06d}.npy": npy(void) for i in range(count)})
        return (
            {"expression": "the yellow square moving to the lower right"},
            {"masks": [{"frame": i, "mask": f"mask-{i:06d}.npy", "void": f"void-{i:06d}.npy"} for i in range(count)]},
            files,
        )
    if task_id == "V02":
        absent = np.arange(count) == 2
        return (
            {"initial_box": boxes[0].tolist()},
            {"boxes": "boxes.npy", "absent": "absent.npy"},
            {"boxes.npy": npy(boxes), "absent.npy": npy(absent)},
        )
    if task_id == "V03":
        lines = [
            f"{i + 1},{k + 1},{x + 1 + 24 * k:g},{y + 1:g},{w:g},{h:g},1,1,1\n"
            for k in range(2)
            for i, (x, y, w, h) in enumerate(boxes)
        ]
        return {}, {"mot_gt": "gt.txt"}, {"gt.txt": "".join(lines).encode()}
    if task_id == "V04":
        offsets = np.asarray([[2, 2], [6, 6], [10, 4]], dtype=np.float64)
        tracks = boxes[None, :, :2] + offsets[:, None]
        occluded = np.zeros((3, count), dtype=bool)
        occluded[1, 0] = occluded[2, 3] = True
        first = [int(np.flatnonzero(~row)[0]) for row in occluded]
        queries = [
            {"id": f"point-{k:06d}", "frame": f, "x": float(tracks[k, f, 0]), "y": float(tracks[k, f, 1])}
            for k, f in enumerate(first)
        ]
        return (
            {"queries": queries, "query_mode": "first"},
            {
                "component": "davis",
                "tracks": "tracks.npy",
                "occluded": "occluded.npy",
                "query_ids": [q["id"] for q in queries],
            },
            {"tracks.npy": npy(tracks), "occluded.npy": npy(occluded)},
        )
    if task_id == "V05":
        files, valid = {}, np.ones((H, W), dtype=bool)
        valid[:, -2:] = False
        for i in range(count - 1):
            files[f"flow-{i:06d}.npy"] = npy((squares[i][..., None] * np.asarray([2, 1])).astype(np.float32))
            files[f"valid-{i:06d}.npy"] = npy(valid)
        return (
            {},
            {
                "rendering": "clean",
                "flows": [
                    {"frame": i, "flow": f"flow-{i:06d}.npy", "valid": f"valid-{i:06d}.npy"} for i in range(count - 1)
                ],
            },
            files,
        )
    if task_id == "V06":
        files = {}
        for i in range(count):
            depth = np.where(squares[i], 1.5, 3.0 + 0.1 * i)
            depth[0, :5] = 0
            files[f"depth-{i:06d}.npy"], files[f"valid-{i:06d}.npy"] = npy(depth), npy(depth > 0)
        return (
            {"intrinsics": INTRINSICS},
            {
                "depths": [
                    {
                        "frame": i,
                        "depth": f"depth-{i:06d}.npy",
                        "valid": f"valid-{i:06d}.npy",
                        "annotation_timestamp_s": i / 10,
                    }
                    for i in range(count)
                ]
            },
            files,
        )
    if task_id == "V07":
        poses = np.repeat(np.eye(4)[None], count, axis=0)
        for i in range(count):
            a = 0.05 * i
            poses[i, :3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
            poses[i, :3, 3] = [0.1 * i, 0.01 * i * i, 0.02 * i]
        valid = np.arange(count) != 4
        return (
            {"intrinsics": INTRINSICS},
            {"convention": "camera_to_world", "poses": "poses.npy", "valid": "valid.npy"},
            {"poses.npy": npy(poses), "valid.npy": npy(valid)},
        )
    if task_id == "V08":
        return (
            {"instruction": "Count the complete repetitions of the action."},
            {"count": 3, "video_id": "synthetic.mp4"},
            {},
        )
    return (
        {"query": "The yellow square reaches the middle.", "duration_s": count / 2},
        {"relevant_windows": [[1, 3], [4, 5]], "qid": 1, "video_id": "synthetic"},
        {},
    )


def pack(path, members, compress):
    """A tar without times or owners, so the same content gives the same bytes."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        for name, data in members:
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o644
            tar.addfile(info, io.BytesIO(data))
    data = gzip.compress(out.getvalue(), mtime=0) if compress else out.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len(data), sha(data)


def one(out, task_id):
    contract, task = TASKS[task_id], FOLDERS[task_id]
    input_id = "synthetic-" + task
    media, online = "video" if task_id in ("V08", "V09") else "frames", contract.temporal_access == "causal"
    count = 12 if media == "video" else 5
    extension = "jpg" if online else "png"
    frames = pictures(count)
    if media == "video":
        mp4, frames = video(frames)
    encoded = [encode(f, extension) for f in frames]
    step = 0.5 if media == "video" else 0.1
    inputs, note, labels = question_and_answer(task_id, count)
    public = {
        "id": input_id,
        "task_id": task_id,
        "benchmark": "synthetic",
        "inputs": inputs,
        "frame_count": count,
        "temporal_access": contract.temporal_access,
        "output_contract": contract.output_help,
        "coordinates": COORDINATES,
        "frames": [
            {
                "index": i,
                "path": f"frames/{i:06d}.{extension}",
                "sha256": sha(data),
                "timestamp_s": round(i * step, 3),
                "width": W,
                "height": H,
            }
            for i, data in enumerate(encoded)
        ],
    }
    question = (canonical(public) + "\n").encode()
    members = [("video.mp4", mp4)] if media == "video" else [(f["path"], d) for f, d in zip(public["frames"], encoded)]
    input_file = f"inputs/{task}/{input_id}.tar"
    input_bytes, input_sha = pack(out / input_file, [("input.json", question), *members], False)

    def rooted(value):  # paths in annotation.json start with the input id
        if isinstance(value, dict):
            return {k: rooted(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rooted(v) for v in value]
        return f"{input_id}/{value}" if isinstance(value, str) and value in labels else value

    note = {
        **rooted(note),
        "schema": "avb.protocol-annotation.v1",
        "task_id": task_id,
        "protocol_sha256": digest(settings_template([task_id])["protocols"][task_id]),
    }
    labels["annotation.json"] = (canonical(note) + "\n").encode()
    files = {f"{input_id}/{name}": data for name, data in sorted(labels.items())}
    record = {
        "files": {n: sha(d) for n, d in files.items()},
        "metadata": {"payload": f"{input_id}/annotation.json"},
        "sample_sha256": digest(public),
    }
    label_file = f"labels/{task}/{input_id}.tar.gz"
    label_bytes, label_sha = pack(
        out / label_file, [*files.items(), (f"{input_id}/record.json", (canonical(record) + "\n").encode())], True
    )
    return {
        "input_id": input_id,
        "task": task,
        "split": "public",
        "online": online,
        "media": media,
        "frames": count,
        "width": W,
        "height": H,
        "input_file": input_file,
        "input_bytes": input_bytes,
        "input_sha256": input_sha,
        "input_json_sha256": sha(question),
        "frames_exact": True,
        "label_file": label_file,
        "label_bytes": label_bytes,
        "label_sha256": label_sha,
    }


def make(out):
    out = pathlib.Path(out)
    rows = [one(out, task_id) for task_id in TASKS]
    (out / "bench-manifest.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n"
    )
    return rows


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"{len(make(sys.argv[1]))} synthetic inputs in {sys.argv[1]}")
