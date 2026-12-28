"""Tests of the agent's side of the seven offline tasks on synthetic inputs. No Docker, no model.

    python -m unittest discover -s adapter/tests

Needs the packages of templates/offline/Dockerfile.
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import pathlib
import pickle
import shutil
import sys
import tarfile
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = pathlib.Path(__file__).resolve().parent
TEMPLATES = HERE.parent / "templates"
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "packages/agent-vision-bench/src"), str(TEMPLATES / "solution")]
import build_manifest  # noqa: E402
import make_fixture  # noqa: E402
from perfect import perfect  # noqa: E402


def load(name):
    """The online tasks have files of the same name, so these get their own module names."""
    spec = importlib.util.spec_from_file_location("offline_" + name, TEMPLATES / "offline" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


avb, prepare = load("avb"), load("prepare")


def setUpModule():
    global FOLDER, DATA, ROWS
    FOLDER = pathlib.Path(tempfile.mkdtemp(prefix="cv-offline-"))
    unittest.addModuleCleanup(shutil.rmtree, FOLDER)
    DATA = FOLDER / "data"
    make_fixture.make(DATA)
    ROWS = {r["task"]: r for r in build_manifest.build(DATA) if not r["online"]}


def unpack(archive, folder):
    with tarfile.open(archive) as tar:
        tar.extractall(folder, filter="data")


class Container:
    """The folders of the agent's container, in a temporary place."""

    def __init__(self, task):
        self.row = ROWS[task]
        root = pathlib.Path(tempfile.mkdtemp(dir=FOLDER))
        self.task, self.input, self.home, self.work, self.submission, self.labels = (
            root / n for n in ("task", "input", "home", "work", "submission", "labels"))
        for folder in (self.home, self.work, self.submission):
            folder.mkdir()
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
        avb.TASK, avb.WORK, avb.SUBMISSION = self.task, self.work, self.submission
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = avb.main(list(arguments))
        return code, json.loads(out.getvalue()) if out.getvalue() else None

    def submitted(self):
        return {p.relative_to(self.submission).as_posix(): p.read_bytes() for p in self.submission.rglob("*") if p.is_file()}


class PrepareTest(unittest.TestCase):
    def test_every_task_gets_its_frames_and_previews(self):
        for task in ROWS:
            with self.subTest(task):
                box = Container(task)
                box.prepare()
                for frame in box.sample["frames"]:
                    self.assertEqual(hashlib.sha256((box.task / frame["path"]).read_bytes()).hexdigest(), frame["sha256"])
                self.assertEqual({p.name for p in box.task.iterdir()}, {"input.json", "frames"})
                self.assertEqual(sorted(p.name for p in box.input.iterdir()), [f"initial-{i:02d}.png" for i in range(4)])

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
        for change, words in ((hashes, "frame 7 of the video differs"), (longer, "has 12 frames, input.json lists 13"),
                              (lambda records: records.pop(), "has 12 frames, input.json lists 11")):
            box = Container("moment-retrieval")
            change(box.sample["frames"])
            (box.task / "input.json").write_text(json.dumps(box.sample))
            with self.assertRaisesRegex(SystemExit, words):
                box.prepare()
            self.assertFalse((box.home / "ready").exists())

    def test_previews(self):
        self.assertEqual([prepare.preview_indices(n) for n in (1, 2, 3, 4, 34)], [[0], [0, 1], [0, 1, 2], [0, 1, 2, 3], [0, 11, 22, 33]])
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
                self.assertEqual(box.avb("validate"), (0, {"valid": True, "files": len(files), "quality_feedback": None}))
                self.assertEqual(box.submitted(), {})
                self.assertEqual(box.avb("submit"), (0, {"submitted": True, "files": len(files), "quality_feedback": None}))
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
        self.assertEqual(box.avb("submit"), (1, {"error": "Prediction must cover the complete timeline", "quality_feedback": None}))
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

    def test_wrong_command(self):
        self.assertEqual(Container("depth").avb("score"), (2, None))


class TemplateTest(unittest.TestCase):
    def test_first_layers_are_shared_with_the_online_tasks(self):
        online = TEMPLATES / "online/Dockerfile"
        if not online.is_file():
            self.skipTest("the online templates are missing")
        head = (TEMPLATES / "offline/Dockerfile").read_text().split("COPY fetch.py")[0]
        self.assertTrue(online.read_text().startswith(head))


if __name__ == "__main__":
    unittest.main()
