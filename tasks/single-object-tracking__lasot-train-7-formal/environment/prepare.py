#!/usr/bin/env python3
"""Put frame 0 and its preview into the agent's container. Runs once, as root, before the agent starts."""
import os
import pathlib
import shutil
import sys

from PIL import Image

sys.path.insert(0, "/input")
import native_stream  # noqa: E402

READY = pathlib.Path("/opt/cv/ready")


def main():
    if READY.exists():
        return
    first = native_stream.current()["frames"][0]
    with Image.open(native_stream.TASK / first["path"]) as image:
        preview = image.convert("RGB")
    preview.thumbnail((768, 768))
    preview.save("/input/initial-00.png", format="PNG")
    for folder, _, files in os.walk(native_stream.TASK):
        for path in [folder, *(os.path.join(folder, name) for name in files)]:
            shutil.chown(path, "agent", "agent")
    READY.touch()


if __name__ == "__main__":
    main()
