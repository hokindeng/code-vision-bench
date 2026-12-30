"""Read the released frame and commit its prediction. Run your own program around these two functions.

    import sys; sys.path.insert(0, "/input")
    from native_stream import current, commit

    view = current()
    while view["frames"]:
        image = "/task/" + view["frames"][0]["path"]
        view = commit(view["current_frame"], {"box": [x, y, width, height]})

In the shell, `avb current` and `avb commit FRAME JSON` do the same.
"""
import hashlib
import http.client
import json
import os
import pathlib
import time
import urllib.error
import urllib.request

SERVER = os.environ.get("CV_STREAM", "http://stream:8000").rstrip("/")
TASK, WORK = pathlib.Path("/task"), pathlib.Path("/work")
MAX_BYTES, TRIES = 1_000_000, 8
_open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def _ask(path, body=None):
    """A lost request is sent again. That is safe: the server takes the same prediction for a sealed frame twice."""
    for attempt in range(1, TRIES + 1):
        try:
            with _open(urllib.request.Request(SERVER + path, data=body), timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            try:
                refusal = json.loads(error.read())["error"]
            except (ValueError, LookupError, TypeError):
                problem = error  # not from the frame server
            else:
                raise ValueError(refusal) from None
        except (OSError, http.client.HTTPException) as error:
            problem = error
        if attempt < TRIES:
            time.sleep(0.25 * attempt)
    raise OSError(f"The frame server does not answer. It does so only while the time of the agent runs: {problem}") from problem


def _write(path, data):
    """A reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f".{path.name}.{os.getpid()}")
    part.write_bytes(data)
    part.replace(path)


def _save(view):
    """Store the released frame, then input.json, in /task."""
    for frame in view["frames"]:
        path = TASK / frame["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != frame["sha256"]:
            _write(path, _ask(f"/frames/{frame['index']}"))
    _write(TASK / "input.json", json.dumps(view, ensure_ascii=False).encode())
    return view


def current():
    """The public input manifest with the one frame that must be answered now. `frames` is empty at the end."""
    return _save(json.loads(_ask("/current")))


def commit(frame, prediction):
    """Seal the prediction for this frame, release the next frame and return the new manifest.

    A sealed prediction cannot be changed. The last commit writes all sealed predictions to /work/prediction.json.
    Raises ValueError with the reason if the prediction is refused; then nothing was sealed.
    """
    body = json.dumps({"frame": frame, "prediction": prediction}, allow_nan=False).encode()
    if len(body) > MAX_BYTES:
        raise ValueError("The prediction for one frame is larger than 1 MB")
    reply = json.loads(_ask("/commit", body))
    if reply["finished"]:
        _write(WORK / "prediction.json", json.dumps(reply["prediction"]).encode())
    return _save(reply["view"])
