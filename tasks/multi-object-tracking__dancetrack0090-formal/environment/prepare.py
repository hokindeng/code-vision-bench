#!/usr/bin/env python3
"""Put frame 0 and its preview into the agent's container. Runs once, as root, before the agent starts.

The frame server cannot be reached yet. It has left frame 0 in a shared volume.
"""
import json
import os
import pathlib
import shutil

from PIL import Image

FIRST, TASK, READY = pathlib.Path("/opt/cv/first"), pathlib.Path("/task"), pathlib.Path("/opt/cv/ready")


def main():
    if READY.exists():
        return
    shutil.copytree(FIRST, TASK, dirs_exist_ok=True)
    first = json.loads((TASK / "input.json").read_text(encoding="utf-8"))["frames"][0]
    with Image.open(TASK / first["path"]) as image:
        preview = image.convert("RGB")
    preview.thumbnail((768, 768))
    preview.save("/input/initial-00.png", format="PNG")
    for folder, _, files in os.walk(TASK):
        for path in [folder, *(os.path.join(folder, name) for name in files)]:
            shutil.chown(path, "agent", "agent")
    READY.touch()


if __name__ == "__main__":
    main()
