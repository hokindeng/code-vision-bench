#!/usr/bin/env python3
"""Take the answer of an offline task. `avb submit` is the client.

    GET  /health                   200 when the server is ready
    POST /uploads                  {"upload": "<id>"}   start a new upload; an unfinished one before it is dropped
    PUT  /uploads/<id>/<name>      one file
    POST /submit                   {"upload": "<id>", "files": {"<name>": <bytes>, ...}}

The last request makes the upload the submission, all at once. It has to list exactly the files that were received.
The submission before it is replaced. Nothing else changes a submission, and the verifier scores this folder.
"""
import json
import os
import pathlib
import re
import secrets
import shutil
import signal
import threading
import time
import urllib.parse

import gate
from gate import Refused

MAX_FILE = 96_000_000  # the scorer accepts no larger array
MAX_UPLOAD = 4_000_000_000  # the largest valid answer: 783 depth maps with the longest number format
MAX_FILES = 5_000


def safe(name):
    parts = name.split("/")
    if (not name or len(name) > 1000 or "\\" in name or not name.isprintable() or any(p in ("", ".", "..") for p in parts)
            or parts[0] == "SUBMITTED"):
        raise Refused(400, f"Not a possible file name: {name[:100]!r}")
    return pathlib.Path(*parts)


class Desk:
    def __init__(self, folder, submission):
        self.folder, self.submission, self.lock = pathlib.Path(folder), pathlib.Path(submission), threading.Lock()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.submission.mkdir(parents=True, exist_ok=True)
        self.upload, self.files, self.receiving = None, {}, 0

    def drop(self, folder):
        """Take a folder away at once, then delete it."""
        old = self.folder / ("old-" + secrets.token_hex(8))
        folder.rename(old)
        return old

    def start(self):
        with self.lock:
            old = self.drop(self.folder / self.upload) if self.upload else None
            self.upload, self.files, self.receiving = secrets.token_hex(8), {}, 0
            (self.folder / self.upload).mkdir()
            reply = {"upload": self.upload}
        if old:
            shutil.rmtree(old, ignore_errors=True)
        return reply

    def current(self, upload):
        if self.upload is None or upload != self.upload:
            raise Refused(409, "This upload is over. Another one was started or submitted")

    def receive(self, upload, name, size, read):
        """Store one file. It belongs to the upload only when it is complete."""
        path = safe(name)
        with self.lock:
            self.current(upload)
            if name in self.files:
                raise Refused(409, f"{name} was sent before")
            if size > MAX_FILE or len(self.files) >= MAX_FILES or sum(self.files.values()) + size > MAX_UPLOAD:
                raise Refused(413, "The answer is too large")
            self.files[name] = size
            self.receiving += 1
        done = False
        try:
            target = self.folder / upload / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "xb") as out:
                while size > 0:
                    chunk = read(min(size, 1 << 20))
                    if not chunk:
                        raise Refused(400, "The file is not complete")
                    size -= len(chunk)
                    out.write(chunk)
            done = True
        except OSError as error:
            raise Refused(400, f"{name} was not stored: {error.strerror or error}") from error
        finally:
            with self.lock:
                if self.upload == upload and done:
                    self.receiving -= 1  # after a failure the upload can never be submitted
        return {"stored": name}

    def submit(self, upload, files):
        with self.lock:
            self.current(upload)
            if self.receiving:
                raise Refused(409, "A file of this upload is not complete")
            if files != self.files or "prediction.json" not in files:
                raise Refused(409, "The list of files is not what was received")
            new = self.folder / upload
            (new / "SUBMITTED").touch()
            old = self.drop(self.submission)
            new.rename(self.submission)
            self.upload = None
        shutil.rmtree(old, ignore_errors=True)
        return {"submitted": True, "files": len(files)}


class Handler(gate.Handler):
    desk = None

    def do_GET(self):
        def make():
            if self.path != "/health":
                raise Refused(404, "Unknown address")
            return b"ok"
        self.answer(make)

    def do_POST(self):
        def make():
            body = self.body(4_000_000)
            if self.path == "/uploads":
                return self.desk.start()
            if self.path != "/submit":
                raise Refused(404, "Unknown address")
            try:
                request = json.loads(body)
                upload, files = request["upload"], request["files"]
            except (ValueError, LookupError, TypeError, RecursionError) as error:
                raise Refused(400, 'Expected {"upload": ..., "files": {...}}') from error
            return self.desk.submit(upload, files)
        self.answer(make)

    def do_PUT(self):
        def make():
            match = re.fullmatch("/uploads/([0-9a-f]{16})/([^?#]+)", self.path)
            size = self.length()
            if match is None or size is None:
                raise Refused(400, "Expected PUT /uploads/<id>/<name> with Content-Length")
            return self.desk.receive(match[1], urllib.parse.unquote(match[2]), size, self.read_some)
        self.answer(make)

    def read_some(self, size):
        """A file may take longer than other requests. It counts only after /submit, which is a request of its own."""
        self.incoming.end = time.monotonic() + gate.IDLE_SECONDS
        return self.rfile.read1(size)


def main():
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    Handler.desk = Desk(os.environ.get("CV_DESK", "/desk"), os.environ.get("CV_SUBMISSION", "/submission"))
    server = gate.Server(("0.0.0.0", int(os.environ.get("CV_PORT", "8000"))), Handler)
    print(f"ready, port {server.server_port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
