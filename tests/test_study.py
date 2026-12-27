"""The tutorial commands keep reproducing the published numbers."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def study(*args, ok=True):
    result = subprocess.run([sys.executable, "-B", "study", *map(str, args)], cwd=ROOT,
                            capture_output=True, text=True, timeout=120)
    if (result.returncode == 0) != ok:
        raise AssertionError(result.stderr or result.stdout)
    return result.stdout


class StudyTests(unittest.TestCase):
    def test_check_and_compare(self):
        self.assertIn("Verified analysis files", study("check"))
        table = study("compare")
        for phrase in ("exploratory", "282 valid pairs", "303 scored with fallbacks", "0 sign reversals"):
            self.assertIn(phrase, table)

    def test_strict_threshold(self):
        self.assertIn("AJ = 0.8000", study("score", "--shift", "1"))
        self.assertIn("AJ = 1.0000", study("score", "--shift", "0.99"))
        self.assertIn("AJ = 0.3333", study("score", "--csv", "study/track.csv"))

    def test_trace_reader(self):
        rows = [{"kind": "session", "input_id": "x", "task": "depth", "run": "primary", "requests": 1},
                {"kind": "item", "index": 0, "item": {"type": "custom_tool_call", "input": "print(1)"}},
                {"kind": "response", "request": 1, "end_s": 2.0, "output": [0]}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.jsonl.gz"
            with gzip.open(path, "wt") as stream:
                stream.writelines(json.dumps(r) + "\n" for r in rows)
            self.assertIn("print(1)", study("trace", path))


if __name__ == "__main__":
    unittest.main()
