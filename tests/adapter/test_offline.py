"""Tests of the agent's side of the seven offline tasks on synthetic inputs. No Docker, no model.

    python -m unittest discover -s tests/adapter

Needs the packages of templates/offline/Dockerfile.
"""

import contextlib
import hashlib
import http.client
import importlib.util
import io
import json
import os
import pathlib
import pickle
import shutil
import socket
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import unittest.mock

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
ADAPTER = HERE.parents[1] / "adapter"
TEMPLATES = ADAPTER / "templates"
sys.path[:0] = [str(HERE), str(ADAPTER), str(TEMPLATES), str(TEMPLATES / "solution")]
import build_manifest  # noqa: E402
import gate  # noqa: E402
import generate  # noqa: E402
import make_fixture  # noqa: E402
from perfect import perfect  # noqa: E402


def load(name):
    """The online tasks have files of the same name, so these get their own module names."""
    spec = importlib.util.spec_from_file_location("offline_" + name, TEMPLATES / "offline" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setUpModule():
    global FOLDER, DATA, ROWS, avb, prepare, server
    FOLDER = pathlib.Path(tempfile.mkdtemp(prefix="cv-offline-"))
    unittest.addModuleCleanup(shutil.rmtree, FOLDER)
    DATA = FOLDER / "data"
    make_fixture.make(DATA)
    generate.Builder(FOLDER, generate.BASE_URL).library(FOLDER / "lib", generate.AGENT_LIB)  # as in a task
    sys.path.insert(0, str(FOLDER / "lib"))
    avb, prepare, server = load("avb"), load("prepare"), load("desk/server")
    ROWS = {r["task"]: r for r in build_manifest.build(DATA) if not r["online"]}


def unpack(archive, folder):
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")


@contextlib.contextmanager
def serving(desk):
    """The submission desk as a server. Gives its port."""
    handler = type("Handler", (server.Handler,), {"desk": desk})
    with gate.Server(("127.0.0.1", 0), handler) as running:
        threading.Thread(target=running.serve_forever, daemon=True).start()
        try:
            yield running.server_port
        finally:
            running.shutdown()


class Container:
    """The folders of the agent's container, in a temporary place."""

    def __init__(self, task):
        self.row = ROWS[task]
        root = pathlib.Path(tempfile.mkdtemp(dir=FOLDER))
        self.task, self.input, self.home, self.work, self.submission, self.labels = (
            root / n for n in ("task", "input", "home", "work", "submission", "labels")
        )
        for folder in (self.home, self.work):
            folder.mkdir()
        self.desk = server.Desk(root / "desk", self.submission)
        unpack(DATA / self.row["input_file"], self.task)
        (self.home / "config.json").write_text(json.dumps({"frames_exact": self.row["frames_exact"]}))
        self.sample = json.loads((self.task / "input.json").read_text())

    def prepare(self):
        prepare.TASK, prepare.INPUT, prepare.HOME = self.task, self.input, self.home
        with contextlib.redirect_stdout(io.StringIO()):
            prepare.main()

    def answer(self):
        """The reference answer in /work. Returns prediction.json."""
        unpack(DATA / self.row["label_file"], self.labels)
        perfect(self.sample, self.labels, self.work)
        return json.loads((self.work / "prediction.json").read_text())

    def write(self, prediction):
        (self.work / "prediction.json").write_text(json.dumps(prediction))

    def avb(self, *arguments):
        """(exit code, printed JSON)"""
        avb.TASK, avb.WORK = self.task, self.work
        out = io.StringIO()
        with serving(self.desk) as port, contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            avb.DESK = f"127.0.0.1:{port}"
            code = avb.main(list(arguments))
        return code, json.loads(out.getvalue()) if out.getvalue() else None

    def submitted(self):
        return {
            p.relative_to(self.submission).as_posix(): p.read_bytes() for p in self.submission.rglob("*") if p.is_file()
        }


class PrepareTest(unittest.TestCase):
    def test_every_task_gets_its_frames_and_previews(self):
        for task in ROWS:
            with self.subTest(task):
                box = Container(task)
                box.prepare()
                for frame in box.sample["frames"]:
                    self.assertEqual(
                        hashlib.sha256((box.task / frame["path"]).read_bytes()).hexdigest(), frame["sha256"]
                    )
                self.assertEqual({p.name for p in box.task.iterdir()}, {"input.json", "frames"})
                self.assertEqual(
                    sorted(p.name for p in box.input.iterdir()), [f"initial-{i:02d}.png" for i in range(4)]
                )

    def test_runs_once(self):
        box = Container("repetition-counting")
        box.prepare()
        shutil.rmtree(box.input)
        box.prepare()
        self.assertFalse(box.input.exists())

    def test_other_video_is_refused(self):
        def hashes(records):
            records[7]["sha256"] = "0" * 64

        def longer(records):
            records.append({**records[-1], "index": len(records), "path": "frames/last.png"})

        for change, words in (
            (hashes, "frame 7 of the video differs"),
            (longer, "has 12 frames, input.json lists 13"),
            (lambda records: records.pop(), "has 12 frames, input.json lists 11"),
        ):
            box = Container("moment-retrieval")
            change(box.sample["frames"])
            (box.task / "input.json").write_text(json.dumps(box.sample))
            with self.assertRaisesRegex(SystemExit, words):
                box.prepare()
            self.assertFalse((box.home / "ready").exists())

    def test_previews(self):
        self.assertEqual(
            [prepare.preview_indices(n) for n in (1, 2, 3, 4, 34)],
            [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 11, 22, 33]],
        )
        box = Container("depth")
        Image.new("L", (1536, 1000)).save(box.task / box.sample["frames"][0]["path"])
        box.prepare()
        with Image.open(box.input / "initial-00.png") as picture:
            self.assertEqual((picture.size, picture.mode), ((768, 500), "RGB"))


class AvbTest(unittest.TestCase):
    def test_reference_answer_is_accepted(self):
        for task in ROWS:
            with self.subTest(task):
                box = Container(task)
                box.answer()
                files = {p.name for p in box.work.iterdir()}
                self.assertEqual(
                    box.avb("validate"), (0, {"valid": True, "files": len(files), "quality_feedback": None})
                )
                self.assertEqual(box.submitted(), {})
                self.assertEqual(
                    box.avb("submit"), (0, {"submitted": True, "files": len(files), "quality_feedback": None})
                )
                self.assertEqual(box.submitted(), {**{n: (box.work / n).read_bytes() for n in files}, "SUBMITTED": b""})

    def test_last_accepted_answer_counts(self):
        box = Container("segmentation")
        prediction = box.answer()
        box.avb("submit")
        (box.work / "masks").mkdir()
        for row in prediction["masks"]:
            shutil.move(box.work / row["path"], box.work / "masks" / row["path"])
            row["path"] = "masks/" + row["path"]
        box.write(prediction)
        (box.work / "notes.txt").write_text("not part of the answer")
        self.assertEqual(box.avb("submit")[0], 0)
        second = box.submitted()
        self.assertEqual(set(second), {"SUBMITTED", "prediction.json", *(row["path"] for row in prediction["masks"])})
        box.write({"masks": []})
        self.assertEqual(
            box.avb("submit"), (1, {"error": "Prediction must cover the complete timeline", "quality_feedback": None})
        )
        self.assertEqual(box.submitted(), second)

    def test_broken_answers_are_refused(self):
        def array(change):
            def apply(box, prediction):
                path = box.work / prediction["depths"][1]["path"]
                change(path, np.load(path))

            return apply

        def not_a_number(path, depth):
            depth[3, 3] = np.nan
            np.save(path, depth)

        def outside(path, depth):
            path.rename(path.parent.parent / "elsewhere.npy")
            path.symlink_to(path.parent.parent / "elsewhere.npy")

        def parent(box, prediction):
            shutil.move(box.work / prediction["depths"][1]["path"], box.work.parent / "other.npy")
            prediction["depths"][1]["path"] = "../other.npy"
            box.write(prediction)

        cases = {
            "no file": array(lambda path, depth: path.unlink()),
            "NaN": array(not_a_number),
            "shape": array(lambda path, depth: np.save(path, depth[:-1])),
            "pickle": array(lambda path, depth: path.write_bytes(pickle.dumps(depth))),
            "objects": array(lambda path, depth: np.save(path, depth.astype(object), allow_pickle=True)),
            "empty": array(lambda path, depth: path.write_bytes(b"")),
            "symlink": array(outside),
            "hard link": array(lambda path, depth: os.link(path, path.with_name("second.npy"))),
            "parent": parent,
            "no prediction.json": lambda box, prediction: (box.work / "prediction.json").unlink(),
            "not JSON": lambda box, prediction: (box.work / "prediction.json").write_text("{"),
            "nested": lambda box, prediction: (box.work / "prediction.json").write_text("[" * 200_000),
            "list": lambda box, prediction: box.write([]),
        }
        for name, change in cases.items():
            with self.subTest(name):
                box = Container("depth")
                change(box, box.answer())
                for command in ("validate", "submit"):
                    code, text = box.avb(command)
                    self.assertEqual((code, set(text)), (1, {"error", "quality_feedback"}))
                    self.assertTrue(text["error"])
                self.assertEqual(box.submitted(), {})

    def test_the_desk_must_answer(self):
        box = Container("repetition-counting")
        box.answer()
        with unittest.mock.patch.object(avb, "TRIES", 2), unittest.mock.patch.object(gate, "REQUEST_SECONDS", -1.0):
            code, text = box.avb("submit")
        self.assertEqual(code, 1)
        # The desk may close the connection while the request is still being sent. Then the system names the error.
        self.assertRegex(text["error"], "no answer from the submission desk|Broken pipe|Connection reset")
        self.assertEqual(box.submitted(), {})

    def test_wrong_command(self):
        self.assertEqual(Container("depth").avb("score"), (2, None))


class DeskTest(unittest.TestCase):
    """What a program that the agent left running could still try."""

    def setUp(self):
        self.box = Container("repetition-counting")
        context = serving(self.box.desk)
        self.port = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def ask(self, method, path, body=b"{}"):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        with contextlib.closing(connection):
            connection.request(method, path, body)
            response = connection.getresponse()
            return response.status, json.loads(response.read())

    def upload(self, files):
        upload = self.ask("POST", "/uploads")[1]["upload"]
        for name, content in files.items():
            self.assertEqual(self.ask("PUT", f"/uploads/{upload}/{name}", content)[0], 200)
        return json.dumps({"upload": upload, "files": {n: len(c) for n, c in files.items()}}).encode()

    def raw(self, *parts, wait=0.0):
        """Send the parts with a pause between them and return everything that comes back."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as connection:
            for number, part in enumerate(parts):
                time.sleep(wait if number else 0)
                try:
                    connection.sendall(part)
                except OSError:
                    return b""
            try:
                return b"".join(iter(lambda: connection.recv(65536), b""))
            except ConnectionResetError:
                return b""

    def test_a_request_begun_in_time_and_finished_later_counts_for_nothing(self):
        body = self.upload({"prediction.json": b"{}"})
        head = b"POST /submit HTTP/1.1\r\nHost: desk\r\nContent-Length: %d\r\n\r\n" % len(body)
        late = gate.REQUEST_SECONDS + 0.3
        for parts in ((head + body[:-1], body[-1:]), (head[:20], head[20:] + body), (b"", head + body)):
            self.assertEqual(self.raw(*parts, wait=late), b"")
            self.assertEqual(self.box.submitted(), {})
        slow = [bytes([b]) for b in head + body]  # always sending does not give more time
        self.assertEqual(self.raw(*slow[:30], b"".join(slow[30:]), wait=late / 25), b"")
        self.assertEqual(self.box.submitted(), {})
        self.assertIn(b"200 OK", self.raw(head + body))
        self.assertEqual(self.box.submitted(), {"prediction.json": b"{}", "SUBMITTED": b""})

    def test_one_connection_carries_one_request(self):
        body = self.upload({"prediction.json": b"{}"})
        submit = b"POST /submit HTTP/1.1\r\nHost: desk\r\nContent-Length: %d\r\n\r\n" % len(body) + body
        reply = self.raw(b"GET /health HTTP/1.1\r\nHost: desk\r\nConnection: keep-alive\r\n\r\n" + submit)
        self.assertEqual(reply.count(b"HTTP/1.1"), 1)
        self.assertIn(b"Connection: close", reply)
        self.assertEqual(self.box.submitted(), {})

    def test_an_upload_counts_only_after_submit(self):
        first = self.upload({"prediction.json": b"1"})
        self.assertEqual(self.ask("POST", "/submit", first)[0], 200)
        second = self.upload({"prediction.json": b"2", "a/b c.npy".replace(" ", "%20"): b"3"})
        self.assertEqual(self.box.submitted(), {"prediction.json": b"1", "SUBMITTED": b""})
        self.assertEqual(self.ask("POST", "/submit", first)[0], 409)
        for wrong in ({"prediction.json": 1}, {"prediction.json": 1, "a/b c.npy": 2}, {}, [], None):
            self.assertEqual(
                self.ask("POST", "/submit", json.dumps({**json.loads(second), "files": wrong}).encode())[0], 409
            )
        self.assertEqual(
            self.ask(
                "POST",
                "/submit",
                json.dumps({**json.loads(second), "files": {"prediction.json": 1, "a/b c.npy": 1}}).encode(),
            )[0],
            200,
        )
        self.assertEqual(self.box.submitted(), {"prediction.json": b"2", "a/b c.npy": b"3", "SUBMITTED": b""})
        upload = json.loads(second)["upload"]
        self.assertEqual(self.ask("PUT", f"/uploads/{upload}/late.npy", b"4")[0], 409)
        self.assertEqual(len(self.box.submitted()), 3)

    def test_a_file_cut_short_is_not_an_answer(self):
        upload = self.ask("POST", "/uploads")[1]["upload"]
        with socket.create_connection(("127.0.0.1", self.port)) as connection:
            connection.sendall(
                b"PUT /uploads/%s/prediction.json HTTP/1.1\r\nContent-Length: 9\r\n\r\nabc" % upload.encode()
            )
            time.sleep(0.3)
            body = json.dumps({"upload": upload, "files": {"prediction.json": 9}}).encode()
            self.assertEqual(self.ask("POST", "/submit", body)[0], 409)
        time.sleep(0.3)
        self.assertEqual(self.ask("POST", "/submit", body)[0], 409)
        self.assertEqual(self.box.submitted(), {})

    def test_no_way_out_of_the_folder(self):
        upload = self.ask("POST", "/uploads")[1]["upload"]
        for name in (
            "../x",
            "%2e%2e/x",
            "..%2fx",
            "a/../../x",
            "/etc/x",
            "a//b",
            "SUBMITTED",
            "SUBMITTED/x",
            "a%00b",
            "a%5cb",
            ".",
            "x" * 1001,
        ):
            self.assertEqual(self.ask("PUT", f"/uploads/{upload}/{name}", b"x")[0], 400, name)
        for path in ("/", "/submission", "/uploads", "/desk"):
            self.assertEqual(self.ask("GET", path)[0], 404)
        for body in (b"", b"x", b"[]", b"[" * 100_000, b'{"upload": 1}'):
            self.assertEqual(self.ask("POST", "/submit", body)[0], 400)
        self.assertEqual(self.ask("POST", "/submit", b'{"upload": null, "files": {}}')[0], 409)


class TemplateTest(unittest.TestCase):
    def test_first_layers_are_shared_with_the_online_tasks(self):
        online = TEMPLATES / "online/Dockerfile"
        if not online.is_file():
            self.skipTest("the online templates are missing")
        head = (TEMPLATES / "offline/Dockerfile").read_text().split("COPY fetch.py")[0]
        self.assertTrue(online.read_text().startswith(head))


if __name__ == "__main__":
    unittest.main()
