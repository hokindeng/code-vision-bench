#!/usr/bin/env python3
"""Check or hand in the answer in /work.

    avb validate    check the format and that the whole input is covered
    avb submit      the same check, then hand in the answer

Neither says anything about how good the answer is. You may submit again before the time is over: the last
accepted answer counts. A refused answer leaves the one before it in place.
"""
import json
import pathlib
import shutil
import sys

HOME = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "lib"))
from agent_video_bench.common import inside  # noqa: E402
from agent_video_bench.tasks import validate_prediction  # noqa: E402

TASK, WORK, SUBMISSION = pathlib.Path("/task"), pathlib.Path("/work"), pathlib.Path("/submission")
BAD_FILE = (ValueError, LookupError, TypeError, AttributeError, ArithmeticError, EOFError, OSError, RecursionError)


def hand_in(files):
    """Copy the listed files. SUBMITTED is written last, so half a copy never counts."""
    (SUBMISSION / "SUBMITTED").unlink(missing_ok=True)
    for old in SUBMISSION.iterdir():
        shutil.rmtree(old) if old.is_dir() and not old.is_symlink() else old.unlink()
    for name in files:
        target = SUBMISSION / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(inside(WORK, name), target)
    (SUBMISSION / "SUBMITTED").touch()


def main(arguments):
    if arguments not in (["validate"], ["submit"]):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        sample = json.loads((TASK / "input.json").read_text(encoding="utf-8"))
        files = validate_prediction(sample, WORK)["files"]
        if arguments == ["submit"]:
            hand_in(files)
    except BAD_FILE as error:
        print(json.dumps({"error": str(error) or type(error).__name__, "quality_feedback": None}))
        return 1
    print(json.dumps({"valid" if arguments == ["validate"] else "submitted": True, "files": len(files), "quality_feedback": None}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
