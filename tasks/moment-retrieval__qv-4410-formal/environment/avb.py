#!/usr/bin/env python3
"""Check or hand in the answer in /work.

    avb validate    check the format and that the whole input is covered
    avb submit      the same check, then hand in the answer

Neither says anything about how good the answer is. You may submit again before the time is over: the last
accepted answer counts. A refused answer leaves the one before it in place.

The answer is copied to another container, the submission desk. It takes answers only while the agent's time runs.
"""
import http.client
import json
import os
import pathlib
import sys
import time
import urllib.parse

HOME = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HOME / "lib"))
from agent_video_bench.common import inside  # noqa: E402
from agent_video_bench.tasks import validate_prediction  # noqa: E402

TASK, WORK, DESK = pathlib.Path("/task"), pathlib.Path("/work"), "desk:8000"
TRIES = 8
BAD_FILE = (ValueError, LookupError, TypeError, AttributeError, ArithmeticError, EOFError, OSError, RecursionError)


def ask(method, path, body, size):
    """The reply of the desk. OSError: there was none, so it may be tried again. ValueError: the desk refused."""
    connection = http.client.HTTPConnection(DESK, timeout=120, blocksize=1 << 20)
    try:
        connection.request(method, path, body, {"Content-Length": str(size)})
        response = connection.getresponse()
        reply = json.loads(response.read())
    except (http.client.HTTPException, json.JSONDecodeError) as error:
        raise OSError(f"no answer from the submission desk: {type(error).__name__}") from error
    finally:
        connection.close()
    if response.status != 200:
        raise ValueError(reply["error"])
    return reply


def post(path, value):
    data = json.dumps(value).encode()
    return ask("POST", path, data, len(data))


def hand_in(files):
    """Send the files, then make them the submission with one last request. Before that, nothing counts."""
    upload, sizes = post("/uploads", {})["upload"], {}
    for name in files:
        with open(inside(WORK, name), "rb") as file:
            sizes[name] = os.fstat(file.fileno()).st_size
            ask("PUT", f"/uploads/{upload}/{urllib.parse.quote(name)}", file, sizes[name])
    post("/submit", {"upload": upload, "files": sizes})


def hand_in_with_patience(files):
    for attempt in range(1, TRIES + 1):
        try:
            return hand_in(files)
        except OSError:
            if attempt == TRIES:
                raise
            time.sleep(0.5 * attempt)


def main(arguments):
    if arguments not in (["validate"], ["submit"]):
        print(__doc__, file=sys.stderr)
        return 2
    try:
        sample = json.loads((TASK / "input.json").read_text(encoding="utf-8"))
        files = validate_prediction(sample, WORK)["files"]
        if arguments == ["submit"]:
            hand_in_with_patience(files)
    except BAD_FILE as error:
        print(json.dumps({"error": str(error) or type(error).__name__, "quality_feedback": None}))
        return 1
    print(json.dumps({"valid" if arguments == ["validate"] else "submitted": True, "files": len(files), "quality_feedback": None}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
