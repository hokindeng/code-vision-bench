#!/usr/bin/env python3
"""Finish the input: decode video.mp4 to the frames the paper's agent received, and make the previews in /input.

Runs once as root, while the image is built or, for a video, when the container starts. The agent's hour has not begun.
"""
import collections
import concurrent.futures
import hashlib
import io
import json
import pathlib
import sys

import cv2
from PIL import Image

TASK, INPUT, HOME = pathlib.Path("/task"), pathlib.Path("/input"), pathlib.Path("/opt/cv")
WORKERS = 2  # one per CPU of the container


def write_frame(picture, record, exact):
    """Save one RGB picture as PNG. The pinned package versions give the same bytes as in the paper."""
    out = io.BytesIO()
    Image.fromarray(picture).save(out, format="PNG")
    data = out.getvalue()
    if exact and hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise SystemExit(f"frame {record['index']} of the video differs from the sha256 in input.json")
    (TASK / record["path"]).write_bytes(data)


def decode(video, records, exact):
    """Write every frame. A few frames at a time are in memory."""
    for folder in {(TASK / r["path"]).parent for r in records}:
        folder.mkdir(parents=True, exist_ok=True)
    capture, count, waiting = cv2.VideoCapture(str(video)), 0, collections.deque()
    with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if count < len(records):
                waiting.append(pool.submit(write_frame, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), records[count], exact))
            count += 1
            if len(waiting) > 4 * WORKERS:
                waiting.popleft().result()
        for job in waiting:
            job.result()
    capture.release()
    if count != len(records):
        raise SystemExit(f"the video has {count} frames, input.json lists {len(records)}")


def preview_indices(count):
    """Four frames spread over the video, the first and the last included."""
    n = min(count, 4)
    return sorted({round(i * (count - 1) / (n - 1)) for i in range(n)}) if n > 1 else [0]


def previews(records):
    INPUT.mkdir(exist_ok=True)
    for number, index in enumerate(preview_indices(len(records))):
        with Image.open(TASK / records[index]["path"]) as source:
            picture = source.convert("RGB")
        picture.thumbnail((768, 768))
        picture.save(INPUT / f"initial-{number:02d}.png", format="PNG")


def main():
    ready, video = HOME / "ready", TASK / "video.mp4"
    if ready.exists():
        return
    records = json.loads((TASK / "input.json").read_text(encoding="utf-8"))["frames"]
    if video.exists():
        decode(video, records, json.loads((HOME / "config.json").read_text(encoding="utf-8"))["frames_exact"])
    previews(records)
    video.unlink(missing_ok=True)  # the paper's agent had the frames only
    ready.touch()
    print(f"{len(records)} frames ready")


if __name__ == "__main__":
    sys.exit(main())
