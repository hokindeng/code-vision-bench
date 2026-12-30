#!/usr/bin/env python3
"""Write the reference answer to /work."""
import json
import pathlib

from perfect import perfect

perfect(json.loads(pathlib.Path("/task/input.json").read_text(encoding="utf-8")), "/tmp/labels", "/work")
