#!/usr/bin/env python3
"""Give the agent one frame at a time. Frame t+1 is sent only after the prediction for frame t is stored.

    GET  /health       200 when the server is ready
    GET  /current      the question, with the frame that must be answered now
    GET  /frames/<i>   the image of frame i, if it is released
    POST /commit       {"frame": t, "prediction": {...}}   store the prediction for frame t, release frame t+1

Every stored prediction is one line of the log. A line is never changed, and the log is what the verifier scores.
The agent runs in another container and can reach nothing here except these four requests.
"""
import json
import os
import pathlib
import re
import signal
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "lib"))
from agent_video_bench.common import canonical  # noqa: E402
from agent_video_bench.tasks import validate_prediction  # noqa: E402

MAX_BODY = 1_000_000
MAX_ANSWER = 15_999_000  # the scorer reads at most 16 MB of JSON
BAD_INPUT = (ValueError, LookupError, TypeError, AttributeError, ArithmeticError, RecursionError)


class Refused(Exception):
    def __init__(self, status, text):
        super().__init__(text)
        self.status = status


def parse(body):
    def no_duplicates(items):
        if len({key for key, _ in items}) != len(items):
            raise ValueError("duplicate key")
        return dict(items)

    def no_constant(name):
        raise ValueError(f"{name} is not a JSON number")
    try:
        request = json.loads(body, object_pairs_hook=no_duplicates, parse_constant=no_constant)
    except (ValueError, RecursionError) as error:
        raise Refused(400, f"The body is not valid JSON: {error}") from error
    if not isinstance(request, dict) or type(request.get("frame")) is not int:
        raise Refused(400, 'Expected {"frame": <integer>, "prediction": {...}}')
    return request["frame"], request.get("prediction")


class Stream:
    def __init__(self, data, log):
        self.data, self.lock = pathlib.Path(data), threading.Lock()
        self.sample = json.loads((self.data / "input.json").read_text(encoding="utf-8"))
        self.count, self.boxes = len(self.sample["frames"]), self.sample["task_id"] == "V02"
        self.rows, self.size = [], 0
        log = pathlib.Path(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log, "a+b")
        self.log.seek(0)
        text = self.log.read()
        whole = text.rfind(b"\n") + 1  # a line without its end was never confirmed to the agent
        self.log.truncate(whole)
        for line in text[:whole].splitlines():
            row = json.loads(line)
            if row["frame"] != len(self.rows):
                raise RuntimeError(f"{log}: line {len(self.rows) + 1} has frame {row['frame']}")
            self.rows.append(row["prediction"])
            self.size += self.size_of(row["frame"], row["prediction"])

    @property
    def cursor(self):
        """The frame to answer now, which is also the number of stored predictions."""
        return len(self.rows)

    def answer_rows(self, frame, prediction):
        """The part of the complete answer that belongs to one frame."""
        return [{"frame": frame, **row} for row in ([prediction] if self.boxes else prediction["detections"])]

    def size_of(self, frame, prediction):
        return len(canonical(self.answer_rows(frame, prediction)))

    def view(self):
        t = self.cursor
        return {**self.sample, "frames": self.sample["frames"][t:t + 1], "current_frame": t}

    def reply(self):
        result = {"view": self.view(), "finished": self.cursor == self.count}
        if result["finished"]:
            rows = [row for t, p in enumerate(self.rows) for row in self.answer_rows(t, p)]
            result["prediction"] = {"boxes": rows} if self.boxes else {"frame_count": self.count, "detections": rows}
        return result

    def check(self, frame, prediction):
        allowed = {"box"} if self.boxes else {"detections"}
        if not isinstance(prediction, dict) or set(prediction) != allowed:
            raise Refused(422, f"The prediction for one frame must have exactly the key {allowed.pop()!r}")
        try:
            with tempfile.TemporaryDirectory() as folder:
                (pathlib.Path(folder) / "prediction.json").write_text(canonical(prediction), encoding="utf-8")
                validate_prediction(self.sample, folder, frame=frame)
        except BAD_INPUT as error:
            raise Refused(422, f"Invalid prediction for frame {frame}: {error}"[:1000]) from error
        if not self.boxes and any(set(d) != {"id", "box", "score"} for d in prediction["detections"]):
            raise Refused(422, "Every detection must have exactly the keys id, box and score")

    def commit(self, frame, prediction):
        with self.lock:
            if not 0 <= frame < self.count:
                raise Refused(409, f"The video has no frame {frame}")
            if frame > self.cursor:
                raise Refused(409, f"Frame {self.cursor} must be committed before frame {frame}")
            if frame < self.cursor:
                if prediction != self.rows[frame]:
                    raise Refused(409, f"Frame {frame} is committed and cannot be changed")
                return self.reply()
            self.check(frame, prediction)
            size = self.size_of(frame, prediction)
            if self.size + size > MAX_ANSWER:
                raise Refused(422, "The complete answer would be larger than 16 MB. Use fewer detections or fewer digits")
            self.log.write((canonical({"frame": frame, "prediction": prediction}) + "\n").encode())
            self.log.flush()
            self.size += size
            self.rows.append(prediction)
            return self.reply()

    def image(self, frame):
        with self.lock:
            cursor = self.cursor
        if frame >= self.count:
            raise Refused(404, f"The video has no frame {frame}")
        if frame > cursor:
            raise Refused(403, f"Frame {frame} is not released. Commit frame {cursor} first")
        return (self.data / self.sample["frames"][frame]["path"]).read_bytes()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    stream = None

    def send(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def answer(self, make):
        try:
            result = make()
        except Refused as refusal:
            self.send(refusal.status, json.dumps({"error": str(refusal)}).encode())
        else:
            if isinstance(result, bytes):
                self.send(200, result, "application/octet-stream")
            else:
                self.send(200, json.dumps(result).encode())

    def do_GET(self):
        def make():
            if self.path == "/health":
                return b"ok"
            if self.path == "/current":
                with self.stream.lock:
                    return self.stream.view()
            frame = re.fullmatch("/frames/(0|[1-9][0-9]{0,8})", self.path)
            if frame is None:
                raise Refused(404, "Unknown address. There are /health, /current, /frames/<number> and /commit")
            return self.stream.image(int(frame[1]))
        self.answer(make)

    def do_POST(self):
        length = self.headers.get("Content-Length", "")
        known = re.fullmatch("[0-9]{1,15}", length) is not None
        body, left = b"", int(length) if known else 0
        small = left <= MAX_BODY
        while left > 0:  # a body that is too large is read and dropped, so that the client gets the answer
            chunk = self.rfile.read(min(left, 1 << 16))
            if not chunk:
                break
            left -= len(chunk)
            body += chunk if small else b""
        self.close_connection |= not known

        def make():
            if self.path != "/commit":
                raise Refused(404, "Predictions go to /commit")
            if not known:
                raise Refused(400, "Content-Length is missing")
            if not small:
                raise Refused(413, "The prediction for one frame is larger than 1 MB")
            return self.stream.commit(*parse(body))
        self.answer(make)

    def log_message(self, *args):
        pass


def main():
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))  # every line of the log is already written
    Handler.stream = Stream(os.environ.get("CV_DATA", "/data"), os.environ.get("CV_LOG", "/stream/commits.jsonl"))
    server = ThreadingHTTPServer(("0.0.0.0", int(os.environ.get("CV_PORT", "8000"))), Handler)
    print(f"{Handler.stream.count} frames, {Handler.stream.cursor} committed, port {server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
