"""Tests of the frame server, its client and the oracle of the two online tasks. Synthetic inputs, no Docker, no model.

python -m unittest discover -s tests/adapter
"""

import concurrent.futures
import contextlib
import http.client
import importlib.util
import io
import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import unittest.mock

HERE = pathlib.Path(__file__).resolve().parent
ADAPTER = HERE.parents[1] / "adapter"
TEMPLATES, ONLINE = ADAPTER / "templates", ADAPTER / "templates/online"
sys.path[:0] = [
    str(HERE),
    str(ADAPTER),
    str(ADAPTER / "templates/solution"),
    str(ADAPTER / "templates/verifier"),
    str(ONLINE),
    str(TEMPLATES),
]
import commits  # noqa: E402
import gate  # noqa: E402
import generate  # noqa: E402
import make_fixture  # noqa: E402

BOX = {"box": [1, 2, 3, 4]}


def module(path):
    spec = importlib.util.spec_from_file_location("online_" + path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def setUpModule():
    global FOLDER, DATA, LIBRARY
    FOLDER = pathlib.Path(tempfile.mkdtemp(prefix="cv-online-"))
    unittest.addModuleCleanup(shutil.rmtree, FOLDER)
    DATA, LIBRARY = {}, FOLDER / "lib"
    generate.Builder(FOLDER, generate.BASE_URL).library(LIBRARY, generate.AGENT_LIB)  # as in a task
    sys.path.insert(0, str(LIBRARY))
    for task_id in ("V02", "V03"):
        row = make_fixture.one(FOLDER / "data", task_id)
        DATA[task_id] = FOLDER / task_id
        for kind in ("input", "label"):
            with tarfile.open(FOLDER / "data" / row[kind + "_file"]) as tar:
                tar.extractall(DATA[task_id] / kind, filter="data")


class Case(unittest.TestCase):
    task_id = "V02"

    def setUp(self):
        self.folder = pathlib.Path(tempfile.mkdtemp(dir=FOLDER))
        self.log = self.folder / "stream/commits.jsonl"
        self.start()

    def tearDown(self):
        self.stop()

    def start(self):
        self.server = subprocess.Popen(
            [sys.executable, "-B", str(ONLINE / "stream/server.py")],
            stdout=subprocess.PIPE,
            text=True,
            env={
                **os.environ,
                "CV_DATA": str(DATA[self.task_id] / "input"),
                "CV_LOG": str(self.log),
                "CV_PORT": "0",
                "CV_FIRST": str(self.folder / "first"),
                "PYTHONPATH": os.pathsep.join([str(LIBRARY), str(TEMPLATES)]),
            },
        )
        self.hello = self.server.stdout.readline()
        self.port = int(self.hello.rsplit(" ", 1)[1])

    def stop(self):
        self.server.terminate()
        self.server.wait()
        self.server.stdout.close()

    def ask(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        with contextlib.closing(connection):
            connection.request(method, path, body, headers or {})
            response = connection.getresponse()
            return response.status, response.read()

    def post(self, value):
        status, body = self.ask("POST", "/commit", value if isinstance(value, bytes) else json.dumps(value).encode())
        return status, json.loads(body)

    def commit(self, frame, prediction=BOX):
        return self.post({"frame": frame, "prediction": prediction})

    def client(self):
        """native_stream.py with its folders in a temporary place."""
        native = module(ONLINE / "native_stream.py")
        native.SERVER = f"http://127.0.0.1:{self.port}"
        native.TASK, native.WORK = self.folder / "task", self.folder / "work"
        return native


class BoxServerTest(Case):
    def test_one_frame_at_a_time(self):
        self.assertEqual(self.ask("GET", "/health"), (200, b"ok"))
        self.assertEqual(self.log.read_bytes(), b"")
        public = json.loads((DATA["V02"] / "input/input.json").read_text())
        for t in range(5):
            view = json.loads(self.ask("GET", "/current")[1])
            self.assertEqual(view, {**public, "frames": public["frames"][t : t + 1], "current_frame": t})
            for i in range(5):
                status, data = self.ask("GET", f"/frames/{i}")
                self.assertEqual(status, 200 if i <= t else 403)
                if i <= t:
                    self.assertEqual(make_fixture.sha(data), public["frames"][i]["sha256"])
            status, reply = self.commit(t)
            self.assertEqual((status, reply["finished"], "prediction" in reply), (200, t == 4, t == 4))
        self.assertEqual((reply["view"]["frames"], reply["view"]["current_frame"]), ([], 5))
        self.assertEqual(commits.to_prediction(self.log, "V02", 5), (reply["prediction"], 5))

    def test_frames_cannot_be_skipped_or_changed(self):
        for frame in (1, 4, 5, -1, 10**30):
            self.assertEqual(self.commit(frame)[0], 409)
        self.assertEqual(self.commit(0)[0], 200)
        before = self.log.read_bytes()
        status, reply = self.commit(0, {"box": [9, 9, 9, 9]})
        self.assertEqual((status, reply["error"]), (409, "Frame 0 is committed and cannot be changed"))
        status, reply = self.commit(0)  # the same again is harmless
        self.assertEqual((status, reply["view"]["current_frame"]), (200, 1))
        self.assertEqual(self.log.read_bytes(), before)

    def test_only_one_of_many_answers_to_a_frame_counts(self):
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            replies = list(pool.map(lambda x: self.commit(0, {"box": [x, 0, 1, 1]})[0], range(24)))
        self.assertEqual(sorted(replies), [200] + [409] * 23)
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_no_other_address(self):
        for path in (
            "/",
            "/frames",
            "/frames/",
            "/frames/01",
            "/frames/+1",
            "/frames/-1",
            "/frames/1.0",
            "/frames/%31",
            "/frames/1/",
            "/frames/0?x",
            "/frames/../input.json",
            "/frames/..%2finput.json",
            "/input.json",
            "//data/input.json",
            "/data/frames/000001.jpg",
            "/stream/commits.jsonl",
            "http://stream:8000/current",
            "/frames/5",
            "/frames/99999999",
        ):
            self.assertEqual(self.ask("GET", path)[0], 404, path)
        self.assertEqual(self.ask("POST", "/current", b"{}")[0], 404)
        for method in ("PUT", "DELETE", "HEAD"):
            self.assertEqual(self.ask(method, "/frames/1")[0], 501)

    def test_malformed_requests(self):
        for body in (
            b"",
            b"x",
            b"[]",
            b"{}",
            b"\xff",
            b'{"frame": true, "prediction": {}}',
            b'{"frame": 0.0, "prediction": {}}',
            b'{"frame": "0"}',
            b'{"frame": 0, "frame": 0, "prediction": {"box": [1,2,3,4]}}',
            b'{"frame": 0, "prediction": {"box": [NaN,2,3,4]}}',
            b'{"frame": ' + b"9" * 5000 + b"}",
            b"[" * 100_000,
        ):
            self.assertEqual(self.post(body)[0], 400, body[:60])
        for prediction in (
            None,
            [],
            {},
            {"box": None},
            {"box": [1, 2, 3]},
            {"box": [1, 2, -3, 4]},
            {"box": [1, 2, 3, "4"]},
            {"box": [1, 2, 3, True]},
            {**BOX, "frame": 1},
            {"boxes": []},
            {"box": "\ud800"},
            {"box": [1, 2, 3, 10**400]},
        ):
            self.assertEqual(self.commit(0, prediction)[0], 422, prediction)
        self.assertEqual(self.post(b'{"frame": 0, "prediction": {"box": [1e999,2,3,4]}}')[0], 422)
        self.assertEqual(self.post(b'{"frame": 0, "prediction": {"box": [1,2,3,4]}}' + b" " * 1_000_000)[0], 413)
        self.assertEqual(self.ask("POST", "/commit", b"{}", {"Content-Length": "x"})[0], 400)
        self.assertEqual(self.log.read_bytes(), b"")
        self.assertEqual(self.commit(0)[0], 200)

    def test_a_commit_begun_in_time_and_finished_later_counts_for_nothing(self):
        """The network to this server closes with the agent's phase. An open connection must not outlive it."""
        body = json.dumps({"frame": 0, "prediction": BOX}).encode()
        head = b"POST /commit HTTP/1.1\r\nHost: stream\r\nContent-Length: %d\r\n\r\n" % len(body)
        get = b"GET /current HTTP/1.1\r\nHost: stream\r\nConnection: keep-alive\r\n\r\n"
        for first, second, replies in (
            (head + body[:-1], body[-1:], 0),
            (head[:30], head[30:] + body, 0),
            (b"", head + body, 0),
            (get, head + body, 1),
        ):
            with socket.create_connection(("127.0.0.1", self.port), timeout=10) as connection:
                connection.sendall(first)
                time.sleep(gate.REQUEST_SECONDS + 0.3)
                try:
                    connection.sendall(second)
                    reply = b"".join(iter(lambda: connection.recv(65536), b""))
                except (ConnectionResetError, BrokenPipeError):
                    reply = b"HTTP/1.1" * replies
            self.assertEqual(reply.count(b"HTTP/1.1"), replies)
            self.assertEqual(self.log.read_bytes(), b"")
        self.assertEqual(self.commit(0)[0], 200)

    def test_frame_0_is_ready_before_the_agent_starts(self):
        """The agent's container cannot reach the server yet, so the frame comes through a shared folder."""
        prepare = module(ONLINE / "prepare.py")
        prepare.FIRST, prepare.TASK, prepare.READY = self.folder / "first", self.folder / "task", self.folder / "ready"
        prepare.TASK.mkdir()
        saved = []
        with (
            unittest.mock.patch("PIL.Image.Image.save", lambda image, path, format: saved.append((path, image.mode))),
            unittest.mock.patch.object(prepare.shutil, "chown"),
        ):
            prepare.main()
            prepare.main()
        self.assertEqual(saved, [("/input/initial-00.png", "RGB")])
        self.assertEqual(
            json.loads((prepare.TASK / "input.json").read_text()), json.loads(self.ask("GET", "/current")[1])
        )
        self.assertEqual([p.name for p in (prepare.TASK / "frames").iterdir()], ["000000.jpg"])

    def test_restart_keeps_the_commits(self):
        self.commit(0)
        self.commit(1)
        self.stop()
        with open(self.log, "ab") as f:
            f.write(b'{"frame": 2, "pred')
        self.start()
        self.assertIn("5 frames, 2 committed", self.hello)
        self.assertEqual(self.commit(1, {"box": [0, 0, 0, 0]})[0], 409)
        self.assertEqual(self.commit(2)[0], 200)
        self.assertEqual(commits.to_prediction(self.log, "V02", 5), (None, 3))

    def test_client(self):
        native = self.client()
        public = json.loads((DATA["V02"] / "input/input.json").read_text())
        view = native.current()
        self.assertEqual([p.name for p in (native.TASK / "frames").iterdir()], ["000000.jpg"])
        with self.assertRaisesRegex(ValueError, "Frame 0 must be committed before frame 3"):
            native.commit(3, BOX)
        with self.assertRaises(ValueError):
            native.commit(0, {"box": [float("nan"), 0, 0, 0]})
        with self.assertRaisesRegex(ValueError, "1 MB"):
            native.commit(0, {"box": ["x" * 1_000_000]})
        while view["frames"]:
            t = view["current_frame"]
            path = native.TASK / view["frames"][0]["path"]
            self.assertEqual(make_fixture.sha(path.read_bytes()), public["frames"][t]["sha256"])
            path.write_bytes(b"damaged")
            self.assertEqual(native.current(), view)
            self.assertEqual(make_fixture.sha(path.read_bytes()), public["frames"][t]["sha256"])
            view = native.commit(t, {"box": [t, 0.5, 1, 1]})
            self.assertEqual(json.loads((native.TASK / "input.json").read_text()), view)
        self.assertEqual(len(list((native.TASK / "frames").iterdir())), 5)
        answer = json.loads((native.WORK / "prediction.json").read_text())
        self.assertEqual(answer["boxes"][3], {"frame": 3, "box": [3, 0.5, 1, 1]})
        (native.WORK / "prediction.json").write_text("{}")  # the file of the agent is not what is scored
        self.assertEqual(commits.to_prediction(self.log, "V02", 5), (answer, 5))

    def test_command(self):
        sys.modules["native_stream"] = self.client()
        self.addCleanup(sys.modules.pop, "native_stream")
        avb = module(ONLINE / "avb.py")
        with self.assertRaisesRegex(ValueError, "0 of 5 frames"):
            avb.run(["validate"])
        self.assertEqual(avb.run(["current"])["current_frame"], 0)
        for t in range(5):
            self.assertEqual(avb.run(["commit", str(t), json.dumps(BOX)])["current_frame"], t + 1)
        self.assertEqual(
            avb.run(["validate"]), {"valid": True, "frames_committed": 5, "frame_count": 5, "quality_feedback": None}
        )
        self.assertTrue(avb.run(["submit"])["submitted"])
        with self.assertRaises(SystemExit):
            avb.run(["commit"])

    def test_oracle(self):
        sys.modules["native_stream"] = self.client()
        self.addCleanup(sys.modules.pop, "native_stream")
        with contextlib.redirect_stdout(io.StringIO()):
            module(ONLINE / "oracle.py").main(DATA[self.task_id] / "label")
        prediction, committed = commits.to_prediction(self.log, self.task_id, 5)
        self.assertEqual(committed, 5)
        if self.task_id == "V02":
            self.assertEqual(
                [row["box"] for row in prediction["boxes"]], [[6 + 2 * i, 10 + i, 12, 12] for i in range(5)]
            )
        else:
            self.assertEqual(
                [(d["frame"], d["id"]) for d in prediction["detections"]], [(t, k) for t in range(5) for k in (1, 2)]
            )


class PeopleServerTest(Case):
    task_id = "V03"
    test_oracle = BoxServerTest.test_oracle

    def person(self, **change):
        return {"id": 1, "box": [1, 2, 3, 4], "score": 0.5, **change}

    def test_detections(self):
        person = self.person()
        for wrong in (
            [self.person(frame=0)],
            [{"id": 1, "box": [1, 2, 3, 4]}],
            [person, person],
            [self.person(id=-1)],
            [self.person(id=1.0)],
            [self.person(id=2**63)],
            [self.person(score=1.1)],
            [None],
            "x",
            None,
        ):
            self.assertEqual(self.commit(0, {"detections": wrong})[0], 422, wrong)
        self.assertEqual(self.commit(0, {**BOX, "detections": []})[0], 422)
        self.assertEqual(self.commit(0, {"detections": []})[0], 200)
        for t in range(1, 5):
            status, reply = self.commit(t, {"detections": [person, self.person(id=t + 1)]})
        self.assertEqual(
            (status, reply["prediction"]["frame_count"], len(reply["prediction"]["detections"])), (200, 5, 8)
        )
        self.assertEqual(commits.to_prediction(self.log, "V03", 5), (reply["prediction"], 5))

    def test_the_complete_answer_stays_readable_for_the_scorer(self):
        """More than 16 MB would be refused by the scorer after the last frame, so it is refused before."""
        spec = importlib.util.spec_from_file_location("server", ONLINE / "stream/server.py")
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)
        stream = server.Stream(DATA["V03"] / "input", self.folder / "log.jsonl")
        self.addCleanup(stream.log.close)
        many = {"detections": [self.person(id=i) for i in range(2000)]}
        size = stream.size_of(0, many)
        server.MAX_ANSWER = 2 * size + 10_000
        stream.commit(0, many)
        stream.commit(1, many)
        with self.assertRaisesRegex(server.Refused, "16 MB"):
            stream.commit(2, many)
        self.assertEqual(stream.cursor, 2)
        for t in (2, 3, 4):
            reply = stream.commit(t, {"detections": []})
        self.assertLessEqual(len(server.canonical(reply["prediction"])), stream.size + 100)


del Case

if __name__ == "__main__":
    unittest.main()
