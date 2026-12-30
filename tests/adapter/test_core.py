"""Tests of manifest, generator, verifier, replay and report on synthetic inputs. No Docker, no model.

    python -m unittest discover -s tests/adapter

Needs the packages of templates/verifier/Dockerfile. The evaluator sources are downloaded once from GitHub, or taken
from CV_REFERENCES. Without them, and for depth without torch, the scoring tests are skipped.
"""

import contextlib
import csv
import importlib.util
import io
import json
import math
import os
import pathlib
import pickle
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import unittest.mock

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ADAPTER = ROOT / "adapter"
sys.path[:0] = [
    str(HERE),
    str(ROOT / "src"),
    str(ADAPTER),
    str(ADAPTER / "templates"),
    str(ADAPTER / "templates/solution"),
    str(ADAPTER / "templates/verifier"),
]
import build_manifest  # noqa: E402
import commits  # noqa: E402
import fetch  # noqa: E402
import generate  # noqa: E402
import make_fixture  # noqa: E402
import replay  # noqa: E402
import report  # noqa: E402
from perfect import perfect  # noqa: E402

from code_vision.bench.manifest import Sample  # noqa: E402
from code_vision.bench.references import fetch_references  # noqa: E402

BEST = {
    "single-object-tracking": 0.8 * 20 / 21
}  # one of five frames has no target, and an overlap above 1.0 is impossible
REFERENCE_TASKS = ["V01", "V03", "V04", "V06", "V07", "V09"]


def setUpModule():
    global FOLDER, DATA, ROWS, REFERENCES
    FOLDER = pathlib.Path(tempfile.mkdtemp(prefix="cv-core-"))
    unittest.addModuleCleanup(shutil.rmtree, FOLDER)
    DATA = FOLDER / "data"
    make_fixture.make(DATA)
    ROWS = {r["task"]: r for r in build_manifest.build(DATA)}
    REFERENCES = pathlib.Path(os.environ.get("CV_REFERENCES", FOLDER / "references"))
    try:
        fetch_references(REFERENCES, REFERENCE_TASKS)
    except OSError:
        REFERENCES = None


def exits(call, *args):
    """The message of the SystemExit that call(*args) must raise."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            call(*args)
    except SystemExit as stop:
        return str(stop.code)
    raise AssertionError("no SystemExit")


class ManifestTest(unittest.TestCase):
    def copy(self):
        folder = pathlib.Path(tempfile.mkdtemp(dir=FOLDER))
        shutil.copytree(DATA, folder / "d")
        return folder / "d"

    def test_nine_rows(self):
        self.assertEqual(set(ROWS), set(generate.TASKS))
        self.assertEqual([t for t, r in ROWS.items() if r["timestamps_s"]], ["camera-trajectory"])
        for row in ROWS.values():
            self.assertNotIn("label", json.dumps(row["card"]))

    def test_missing_and_changed_archives_stop(self):
        data = self.copy()
        (data / ROWS["depth"]["label_file"]).unlink()
        with open(data / ROWS["segmentation"]["input_file"], "ab") as f:
            f.write(b"x")
        text = exits(build_manifest.build, data)
        self.assertIn("missing    " + ROWS["depth"]["label_file"], text)
        self.assertIn("different  " + ROWS["segmentation"]["input_file"], text)
        (data / "bench-manifest.jsonl").unlink()
        self.assertIn("not complete", exits(build_manifest.build, data))

    def test_card_is_the_card_of_the_paper(self):
        for row in ROWS.values():
            public = build_manifest.read_input_json(DATA / row["input_file"], row["input_json_sha256"])
            path = FOLDER / "sample.json"
            path.write_text(
                json.dumps(
                    {
                        "schema": "avb.sample.v1",
                        "split": "discovery-dev",
                        "source_id": "s",
                        "source_family": "s",
                        "synthetic": True,
                        "provenance": {"license": "x", "source_uri": "x", "exposure": "x"},
                        **{k: public[k] for k in ("id", "task_id", "benchmark", "frames", "inputs")},
                    }
                )
            )
            paper = Sample(path, verify_files=False).task_card(0 if row["online"] else None)
            paper = json.loads(
                json.dumps(paper).replace("AVB_INPUT/input.json", "/task/input.json").replace("AVB_INPUT", "/task")
            )
            self.assertEqual(row["card"], paper)


class FetchTest(unittest.TestCase):
    def archive(self, members):
        folder = pathlib.Path(tempfile.mkdtemp(dir=FOLDER))
        _, sha = make_fixture.pack(folder / "a.tar.gz", members, True)
        return folder, (folder / "a.tar.gz").as_uri(), sha

    def test_unpacks_and_leaves_no_archive(self):
        folder, url, sha = self.archive([("a/b.txt", b"1")])
        fetch.fetch(url, sha, folder / "out")
        self.assertEqual((folder / "out/a/b.txt").read_bytes(), b"1")
        self.assertEqual({p.name for p in folder.iterdir()}, {"a.tar.gz", "out"})

    def test_wrong_content_is_refused(self):
        folder, url, sha = self.archive([("a", b"1")])
        with self.assertRaisesRegex(ValueError, "0" * 64):
            fetch.fetch(url, "0" * 64, folder / "out")
        self.assertFalse((folder / "out").exists())

    def test_no_way_out_of_the_folder(self):
        folder, url, sha = self.archive([("../evil", b"1")])
        with self.assertRaises(tarfile.TarError):
            fetch.fetch(url, sha, folder / "out")
        self.assertFalse((folder / "evil").exists())


@unittest.skipUnless(
    (ADAPTER / "templates/offline").is_dir() and (ADAPTER / "templates/online").is_dir(),
    "the templates are not complete",
)
class GeneratorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = FOLDER / "manifest.jsonl"
        cls.manifest.write_text("".join(json.dumps(r) + "\n" for r in ROWS.values()))
        cls.out = FOLDER / "bundle"
        generate.generate(cls.manifest, cls.out)

    def test_same_bytes_every_time_and_every_change_is_found(self):
        again = FOLDER / "again"
        generate.generate(self.manifest, again)
        self.assertEqual(generate.differences(self.out, again), [])
        name = ROWS["depth"]["name"]
        with open(again / "tasks" / name / "instruction.md", "a") as f:
            f.write("x")
        (again / "tasks" / name / "extra").touch()
        (again / "registry.json").unlink()
        self.assertEqual(
            generate.differences(self.out, again),
            [
                "different  tasks/" + name + "/instruction.md",
                "missing    registry.json",
                "unexpected tasks/" + name + "/extra",
            ],
        )

    def test_no_token_is_left(self):
        for path in generate.files_of(self.out).values():
            if path.name in generate.RENDERED:
                self.assertNotRegex(path.read_text(encoding="utf-8"), r"\{\{\w+\}\}")

    def test_labels_are_named_only_for_verifier_and_oracle(self):
        for row in ROWS.values():
            task = self.out / "tasks" / row["name"]
            for path in [
                task / "instruction.md",
                task / "task.toml",
                *(p for p in (task / "environment").rglob("*") if p.is_file()),
            ]:
                text = path.read_text(encoding="utf-8")
                self.assertNotIn(row["label_sha256"], text)
                self.assertNotIn(row["label_file"], text)

    def test_no_way_to_the_answers_at_any_time(self):
        """Harbor applies the network of [environment] again when the agent's phase is over. Programs may still run then."""
        import tomllib

        # The last three pass requests on to GitHub, which serves reference answers of two datasets.
        closed = (
            "huggingface.co",
            "hf.co",
            "github.com",
            "githubusercontent.com",
            "googleapis.com",
            "google.com",
            "jsdelivr.net",
            "pypi.org",
            "pythonhosted.org",
            "debian.org",
        )
        for path in [*(self.out / "tasks").glob("*/task.toml"), *(ROOT / "tasks").glob("*/task.toml")]:
            task = tomllib.loads(path.read_text())
            setup, agent = task["environment"], task["agent"]
            helper = "stream" if "object-tracking" in path.parent.name else "desk"
            with self.subTest(task=path.parent.name):
                self.assertEqual(
                    (setup["network_mode"], agent["network_mode"], task["verifier"]["environment"]["network_mode"]),
                    ("allowlist", "allowlist", "no-network"),
                )
                self.assertEqual(agent["allowed_hosts"], [helper])
                self.assertNotIn(helper, setup["allowed_hosts"])
                self.assertFalse([h for h in setup["allowed_hosts"] if h.endswith(closed) or "*" in h])
                self.assertEqual([(a["service"]) for a in task["artifacts"]], [helper])
                self.assertIn(f"  {helper}:\n", (path.parent / "environment/docker-compose.yaml").read_text())

    def test_harbor_accepts_every_file(self):
        if importlib.util.find_spec("harbor") is None:
            self.skipTest("harbor is not installed")
        import tomllib

        import yaml
        from harbor.models.job.config import JobConfig
        from harbor.models.registry import Registry
        from harbor.models.task.config import TaskConfig

        for path in (self.out / "tasks").glob("*/task.toml"):
            TaskConfig.model_validate(tomllib.loads(path.read_text()))
        for path in (self.out / "configs").glob("*.yaml"):
            JobConfig.model_validate(yaml.safe_load(path.read_text()))
        self.assertEqual(
            [d.name for d in Registry.from_path(self.out / "registry.json").datasets], list(generate.TASKS)
        )

    def test_local_data(self):
        out = FOLDER / "local"
        generate.generate(self.manifest, out, "http://172.17.0.1:9", only=["depth__*"])
        self.assertEqual([p.name for p in (out / "tasks").iterdir()], [ROWS["depth"]["name"]])
        text = (out / "configs/oracle.yaml").read_text()
        self.assertIn('extra_allowed_hosts: ["172.17.0.1"]', text)
        self.assertIn("registry_path: registry.json", text)
        self.assertFalse((out / "configs/quick.yaml").exists())

    def test_does_not_delete_other_folders(self):
        out = FOLDER / "foreign"
        (out / "tasks/mine").mkdir(parents=True)
        self.assertIn("did not write", exits(generate.generate, self.manifest, out))
        self.assertTrue((out / "tasks/mine").exists())


class VerifierTest(unittest.TestCase):
    """score.py as a program, in the folder layout of a task."""

    @classmethod
    def setUpClass(cls):
        if REFERENCES is None:
            raise unittest.SkipTest("the evaluator sources cannot be downloaded; set CV_REFERENCES")
        cls.tests = FOLDER / "tests"
        generate.Builder(FOLDER, generate.BASE_URL).verifier(cls.tests)

    def given(self, task):
        """(row, input.json, folder with labels/ and an empty answer/)"""
        if task == "depth" and importlib.util.find_spec("torch") is None:
            self.skipTest("depth needs torch")
        row, folder = ROWS[task], pathlib.Path(tempfile.mkdtemp(dir=FOLDER))
        with tarfile.open(DATA / row["label_file"]) as tar:
            tar.extractall(folder / "labels", filter="data")
        (folder / "sample.json").write_text(generate.sample_json(row))
        (folder / "answer").mkdir()
        return row, build_manifest.read_input_json(DATA / row["input_file"], row["input_json_sha256"]), folder

    def run_score(self, row, folder, submit=True, log=None, program="score.py"):
        answer = folder / "answer"
        if submit and not row["online"]:
            (answer / "SUBMITTED").touch()
        elif submit and log is None:
            log = replay.commit_log(json.loads((answer / "prediction.json").read_text()), row)
        if row["online"]:
            (folder / "commits.jsonl").write_text(log or "")
        shutil.rmtree(folder / "out", ignore_errors=True)
        return subprocess.run(
            [
                sys.executable,
                "-B",
                str(self.tests / program),
                *(
                    x
                    for k, v in {
                        "sample": "sample.json",
                        "labels": "labels",
                        "submission": "answer",
                        "commits": "commits.jsonl",
                        "out": "out",
                    }.items()
                    for x in ("--" + k, str(folder / v))
                ),
                "--references",
                str(REFERENCES),
            ],
            capture_output=True,
            text=True,
        )

    def score(self, row, folder, **options):
        run = self.run_score(row, folder, **options)
        self.assertEqual(run.returncode, 0, run.stderr)
        score, reward = (json.loads((folder / "out" / n).read_text()) for n in ("score.json", "reward.json"))
        self.assertEqual(list(reward), ["reward", "valid", row["metric"]])
        self.assertEqual(list(reward.values()), [score["reward"], int(score["valid"]), score["value"]])
        self.assertTrue(0 <= score["reward"] <= 1)
        self.assertEqual(score["valid"], score["reason"] is None)
        return score

    def refused(self, row, folder, words, **options):
        score = self.score(row, folder, **options)
        self.assertEqual((score["valid"], score["reward"]), (False, 0))
        self.assertIn(words, score["reason"])
        return score

    def answer(self, task, change=None):
        """The score of the reference answer after change(prediction, folder)."""
        row, public, folder = self.given(task)
        perfect(public, folder / "labels", folder / "answer")
        if change:
            path = folder / "answer/prediction.json"
            prediction = json.loads(path.read_text())
            changed = change(prediction, folder / "answer")
            path.write_text(json.dumps(prediction if changed is None else changed))
        return row, folder

    def test_reference_answer_is_the_best_and_no_answer_gets_nothing(self):
        for task, row in ROWS.items():
            with self.subTest(task):
                _, folder = self.answer(task)
                best = self.score(row, folder)
                self.assertTrue(best["valid"])
                self.assertAlmostEqual(best["value"], BEST.get(task, float(row["higher_is_better"])), places=7)
                self.assertAlmostEqual(best["reward"], BEST.get(task, 1), places=7)
                row, _, folder = self.given(task)
                none = self.refused(row, folder, "0 of 5 frames" if row["online"] else "not submitted", submit=False)
                self.assertEqual(none["frames_committed"], 0 if row["online"] else None)
                if row["higher_is_better"]:
                    self.assertLess(none["value"], best["value"])
                else:
                    self.assertGreater(none["value"], best["value"])

    def test_values_worked_out_by_hand(self):
        def flow(prediction, folder):  # 3 px right and 4 px down too much, everywhere
            for r in prediction["flows"]:
                np.save(folder / r["path"], np.load(folder / r["path"]) + np.asarray([3, 4], np.float32))

        def depth(prediction, folder):  # 10 percent too far, everywhere
            for r in prediction["depths"]:
                np.save(folder / r["path"], np.load(folder / r["path"]) * np.float32(1.1))

        def points(prediction, folder):  # 3 px in the 256 grid: outside 1 and 2, inside 4, 8 and 16
            np.save(folder / "tracks.npy", np.load(folder / "tracks.npy") + np.asarray([3 * 64 / 256, 0]))

        def masks(prediction, folder):  # everything empty
            for r in prediction["masks"]:
                np.save(folder / r["path"], np.zeros((48, 64), np.uint8))

        def camera(prediction, folder):  # turned, moved and scaled as a whole: the alignment removes it
            turn = np.asarray([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
            for r in prediction["poses"]:
                m = np.asarray(r["matrix"])
                m[:3, :3], m[:3, 3] = turn @ m[:3, :3], 7 * turn @ m[:3, 3] + 5
                r["matrix"] = m.tolist()

        def boxes(prediction, folder):  # half the height from frame 1 on: overlap 0.5 is above 0.00 to 0.45
            for r in prediction["boxes"][1:]:
                r["box"][3] /= 2

        def one_person(prediction, folder):  # one of two people, otherwise exact: DetA 0.5, AssA 1
            prediction["detections"] = [d for d in prediction["detections"] if d["id"] == 1]

        cases = {
            "optical-flow": (flow, 5),
            "depth": (depth, 0.1),
            "point-tracking": (points, 0.6),
            "segmentation": (masks, 0),
            "camera-trajectory": (camera, 0),
            "single-object-tracking": (boxes, (20 + 3 * 10) / 21 / 5),
            "multi-object-tracking": (one_person, math.sqrt(0.5)),
            "repetition-counting": (lambda p, f: {"count": 5}, 2 / 3.1),
            "moment-retrieval": (lambda p, f: {"moments": p["moments"][:1]}, 0.5),
        }
        self.assertEqual(set(cases), set(ROWS))
        for task, (change, value) in cases.items():
            with self.subTest(task):
                row, folder = self.answer(task, change)
                score = self.score(row, folder)
                self.assertTrue(score["valid"])
                self.assertAlmostEqual(score["value"], value, places=6)
                self.assertAlmostEqual(score["reward"], value if row["higher_is_better"] else 1 / (1 + value), places=6)

    def test_broken_files_are_failed_attempts(self):
        def replaced(content):
            def change(prediction, folder):
                path = folder / prediction["masks"][0]["path"]
                path.unlink()
                content(path)

            return change

        class Bomb:
            def __reduce__(self):
                return os.mkdir, (str(FOLDER / "exploded"),)

        blank = np.zeros((48, 64))
        cases = {
            "missing": lambda p: None,
            "empty": lambda p: p.touch(),
            "text": lambda p: p.write_text("hello"),
            "wrong shape": lambda p: np.save(p, np.zeros((64, 48), np.uint8)),
            "wrong type": lambda p: np.save(p, blank),
            "not binary": lambda p: np.save(p, blank.astype(np.uint8) + 2),
            "pickle": lambda p: np.save(p, np.asarray([Bomb()], dtype=object), allow_pickle=True),
            "bare pickle": lambda p: p.write_bytes(pickle.dumps(Bomb())),
            "link": lambda p: p.symlink_to("/etc/hostname"),
            "folder": lambda p: p.mkdir(),
        }
        for name, content in cases.items():
            with self.subTest(name):
                row, folder = self.answer("segmentation", replaced(content))
                self.refused(row, folder, "invalid submission")
        self.assertFalse((FOLDER / "exploded").exists())

    def test_broken_predictions_are_failed_attempts(self):
        nested = "[" * 200_000
        cases = [
            ("repetition-counting", '{"count": NaN}'),
            ("repetition-counting", '{"count": -1}'),
            ("repetition-counting", '{"count": "3"}'),
            ("repetition-counting", '{"count": 1, "count": 2}'),
            ("repetition-counting", "[]"),
            ("repetition-counting", ""),
            ("repetition-counting", nested),
            ("repetition-counting", '{"count": 1' + "0" * 400 + "}"),
            ("moment-retrieval", '{"moments": [{"start_s": 1, "end_s": 99, "score": 1}]}'),
            ("moment-retrieval", '{"moments": [{"start_s": 1, "end_s": 2}]}'),
            ("segmentation", '{"masks": [{"frame": 0, "path": "../sample.json"}]}'),
            ("segmentation", '{"masks": 5}'),
            ("camera-trajectory", '{"convention": "camera_to_world", "poses": []}'),
        ]
        for task, text in cases:
            with self.subTest(task=task, text=text[:60]):
                row, _, folder = self.given(task)
                (folder / "answer/prediction.json").write_text(text)
                self.refused(row, folder, "invalid submission")

    def test_refusals_say_what_is_wrong(self):
        from code_vision.bench.common import Invalid
        from code_vision.bench.tasks import array, box, number, probability

        np.save(FOLDER / "m.npy", np.zeros((48, 64), np.int64))
        np.save(FOLDER / "s.npy", np.float32(1))
        for call, text in (
            (lambda: number(None, "count"), "Expected a finite number for count, got nothing"),
            (lambda: number("3", "count"), "Expected a finite number for count, got str"),
            (lambda: number(True, "count"), "Expected a finite number for count, got bool"),
            (lambda: number(math.inf, "count"), "Expected a finite number for count, got inf"),
            (lambda: probability(None), "Expected a finite number for score, got nothing"),
            (lambda: box(["1", 2, 3, 4]), "Expected a finite number for box, got str"),
            (
                lambda: array(FOLDER, "m.npy", (48, 64), "bu", 10**6),
                "m.npy: expected bool or unsigned integer 48x64, got int64 48x64",
            ),
            (lambda: array(FOLDER, "s.npy", (48, 64), "f", 10**6), "s.npy: expected float 48x64, got float32 scalar"),
        ):
            with self.subTest(text), self.assertRaises(Invalid) as caught:
                call()
            self.assertEqual(str(caught.exception), text)

    def test_no_accepted_answer_breaks_the_scorer(self):
        """The largest numbers the check accepts are scored in every task. Larger ones are refused by the check, with a reason."""

        def arrays(plural):
            def change(value, prediction, folder):
                for r in prediction[plural]:
                    np.save(folder / r["path"], np.full_like(np.load(folder / r["path"]), value, dtype=np.float64))

            return change

        def tracks(value, prediction, folder):
            np.save(folder / "tracks.npy", np.full_like(np.load(folder / "tracks.npy"), value, dtype=np.float64))

        def boxes(plural):
            def change(value, prediction, folder):
                for i, r in enumerate(prediction[plural]):
                    r["box"] = [value, -value, value, value] if i % 2 else [-value, value, value, value]

            return change

        def camera(value, prediction, folder):
            for i, r in enumerate(prediction["poses"]):
                for j in range(3):
                    r["matrix"][j][3] = value * (-1) ** (i + j)

        cases = {
            "optical-flow": arrays("flows"),
            "depth": arrays("depths"),
            "point-tracking": tracks,
            "camera-trajectory": camera,
            "single-object-tracking": boxes("boxes"),
            "multi-object-tracking": boxes("detections"),
            "repetition-counting": lambda value, prediction, folder: {"count": value},
        }
        for task, change in cases.items():
            whole = (
                [10**21, 2**64, 10**300]
                if task in ("repetition-counting", "single-object-tracking", "multi-object-tracking")
                else []
            )
            for value in (1e9, 1e155, 1e200, 1e308, *whole):
                with self.subTest(task=task, value=value):
                    row, folder = self.answer(task, lambda prediction, folder: change(value, prediction, folder))
                    if value == 1e9:
                        self.assertTrue(self.score(row, folder)["valid"])
                    else:
                        self.refused(row, folder, "invalid submission")

    def test_a_scorer_that_fails_on_one_answer_counts_it_as_failed(self):
        row, folder = self.answer("repetition-counting", lambda prediction, folder: {"count": 3})
        program = (self.tests / "score.py").read_text()
        (self.tests / "broken.py").write_text(
            program.replace(
                'if __name__ == "__main__":',
                """
real = ProtocolMetrics.score
def score(self, sample, root, annotation):
    if "fallback" not in str(root):
        raise ZeroDivisionError("like a bug")
    return real(self, sample, root, annotation)
ProtocolMetrics.score = score
if __name__ == "__main__":""",
            )
        )
        self.refused(
            row, folder, "the scorer failed on this answer: ZeroDivisionError: like a bug", program="broken.py"
        )

    def test_every_detection_its_own_track(self):
        """TrackEval would need (people + tracks) squared cells: 3 TB for this answer."""

        def many(prediction, folder):
            return {
                "frame_count": 5,
                "detections": [
                    {"frame": t, "id": 60_000 * t + i, "box": [6 + 2 * t, 10 + t, 12, 12], "score": 1}
                    for t in range(5)
                    for i in range(12_000)
                ],
            }

        row, folder = self.answer("multi-object-tracking", many)
        identity = self.score(row, folder)["statistics"]["identity"]
        self.assertEqual((identity["IDTP"], identity["IDFN"], identity["IDFP"]), (1, 9, 59_999))

    def test_identity_counts_are_those_of_trackeval(self):
        from code_vision.bench import protocol_metrics
        from code_vision.bench.references import trackeval_modules

        evaluator, rng = trackeval_modules(REFERENCES)[1]({"PRINT_CONFIG": False}), np.random.default_rng(3)
        for people, tracks, frames in ((3, 5, 20), (8, 30, 40), (30, 8, 40), (12, 200, 60), (1, 1, 1)):
            here = [
                (np.flatnonzero(rng.random(people) < 0.7), np.flatnonzero(rng.random(tracks) < 0.3))
                for _ in range(frames)
            ]
            data = {
                "num_gt_ids": people,
                "num_tracker_ids": tracks,
                "gt_ids": [a for a, _ in here],
                "tracker_ids": [b for _, b in here],
                "similarity_scores": [rng.random((len(a), len(b))) for a, b in here],
                "num_gt_dets": sum(len(a) for a, _ in here),
                "num_tracker_dets": sum(len(b) for _, b in here),
            }
            if not data["num_tracker_dets"]:
                continue
            with unittest.mock.patch.object(protocol_metrics, "MANY_TRACKS", 0):
                self.assertEqual(protocol_metrics.identity_metrics(evaluator, data), evaluator.eval_sequence(data))

    def test_huge_identities_do_not_break_the_scorer(self):
        def huge(prediction, folder):
            for d in prediction["detections"]:
                d["id"] += 2**61

        row, folder = self.answer("multi-object-tracking", huge)
        self.assertEqual(self.score(row, folder)["value"], 1)

    def test_unfinished_stream(self):
        row, folder = self.answer("single-object-tracking")
        log = replay.commit_log(json.loads((folder / "answer/prediction.json").read_text()), row)
        lines = log.splitlines(keepends=True)
        score = self.refused(row, folder, "3 of 5 frames", log="".join(lines[:3]))
        self.assertEqual(score["frames_committed"], 3)
        self.refused(row, folder, "4 of 5 frames", log=log.rstrip("\n"))
        self.assertEqual(self.score(row, folder, log=log)["frames_committed"], 5)

    def test_a_broken_verifier_writes_no_reward(self):
        row, folder = self.answer("point-tracking")
        with open(folder / "labels" / row["input_id"] / "tracks.npy", "ab") as f:
            f.write(b"x")
        run = self.run_score(row, folder)
        self.assertNotEqual(run.returncode, 0)
        self.assertFalse((folder / "out").exists())
        row, folder = self.answer("single-object-tracking")
        self.assertNotEqual(self.run_score(row, folder, log='{"frame": 1, "prediction": {}}\n').returncode, 0)

    def test_replay(self):
        """Published scores are found equal, a changed one and a lost file are reported, finished work is not repeated."""
        try:
            import zstandard
        except ImportError:
            self.skipTest("replay needs zstandard")
        data, published = FOLDER / "replay-data", []
        shutil.copytree(DATA, data)
        for task in ("repetition-counting", "multi-object-tracking"):
            row, folder = self.answer(task)
            for run, submit in (("primary", True), ("repeat", False)):
                score = (
                    self.score(row, folder, submit=submit, log=None if submit or not row["online"] else "")
                    if submit
                    else None
                )
                if not submit:
                    empty, _, bare = self.given(task)
                    score = self.score(empty, bare, submit=False)
                published.append(
                    {
                        "input_id": row["input_id"],
                        "task": task,
                        "system": "agent",
                        "run": run,
                        "metric": row["metric"],
                        "value": score["value"],
                        "fallback": not submit,
                        **{k: json.dumps(score[k]) for k in ("auxiliary", "statistics")},
                    }
                )
            path = data / f"predictions/agent/{task}/{row['input_id']}__primary.tar.zst"
            path.parent.mkdir(parents=True)
            _, _ = make_fixture.pack(
                FOLDER / "p.tar", [("prediction.json", (folder / "answer/prediction.json").read_bytes())], False
            )
            path.write_bytes(zstandard.compress((FOLDER / "p.tar").read_bytes()))

        def go(rows):
            (data / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            run = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ADAPTER / "replay.py"),
                    "predictions",
                    "--data-dir",
                    str(data),
                    "--work",
                    str(FOLDER / "replay-work"),
                ],
                capture_output=True,
                text=True,
            )
            return run.returncode, run.stdout + run.stderr

        code, text = go(published)
        self.assertEqual(code, 0, text)
        self.assertIn("4 equal, 0 different, 0 missing", text)
        code, text = go([{**published[0], "value": 0.5}, *published[1:]])
        self.assertEqual(code, 1)
        self.assertIn("4 checked before, 0 to do", text)
        self.assertIn("3 equal, 1 different, 0 missing", text)
        path.unlink()
        code, text = go(published)
        self.assertEqual(code, 1)
        self.assertIn("1 missing", text)
        shutil.rmtree(data / "labels")
        code, text = go(published)
        self.assertEqual(code, 1)
        self.assertIn("9 input or label archives are missing", text)


class CommitsTest(unittest.TestCase):
    def test_detections_keep_their_frame(self):
        path = FOLDER / "log.jsonl"
        path.write_text(
            '{"frame": 0, "prediction": {"detections": []}}\n'
            '{"frame": 1, "prediction": {"detections": [{"id": 4, "box": [1, 2, 3, 4], "score": 0.5}]}}\n'
        )
        self.assertEqual(
            commits.to_prediction(path, "V03", 2),
            ({"frame_count": 2, "detections": [{"id": 4, "box": [1, 2, 3, 4], "score": 0.5, "frame": 1}]}, 2),
        )
        path.write_text("")
        self.assertEqual(commits.to_prediction(path, "V03", 2), (None, 0))

    def test_a_lost_log_is_not_a_zero(self):
        with self.assertRaises(FileNotFoundError):
            commits.to_prediction(FOLDER / "none.jsonl", "V03", 2)


class ReportTest(unittest.TestCase):
    def job(self, *trials):
        """trials: (name, score or None, time, extra keys of result.json)"""
        job = pathlib.Path(tempfile.mkdtemp(dir=FOLDER))
        for n, (name, score, started, extra) in enumerate(trials):
            trial = job / f"{name[:32]}__{n}"
            (trial / "verifier").mkdir(parents=True)
            (trial / "result.json").write_text(
                json.dumps(
                    {
                        "task_name": "code-vision/" + name,
                        "started_at": started,
                        "agent_info": {"name": "a", "model_info": None},
                        **extra,
                    }
                )
            )
            if score:
                (trial / "verifier/score.json").write_text(json.dumps(score))
        return job

    @staticmethod
    def count_score(name, value, valid=True):
        return {
            "schema": "code-vision.score.v1",
            "name": name,
            "task": "repetition-counting",
            "value": value,
            "valid": valid,
            "statistics": {},
        }

    def run_report(self, *arguments):
        run = subprocess.run(
            [sys.executable, "-B", str(ADAPTER / "report.py"), *map(str, arguments)],
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return run.returncode, run.stdout + run.stderr

    def test_constants_are_the_published_values(self):
        with open(ROOT / "results/tables/first-attempts.csv", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["split"] == "All"]
        ours = [(m, "up" if up else "down", n, a, s) for m, up, n, a, s in report.TASKS.values()]
        self.assertEqual(
            ours,
            [
                (
                    r["metric"],
                    r["direction"],
                    int(r["n"]),
                    round(float(r["agent"]), 4),
                    round(float(r["specialist"]), 4),
                )
                for r in rows
            ],
        )
        self.assertEqual(sum(row[2] for row in ours), 303)

    def test_flow_is_pooled(self):
        flow = [
            {"value": 1, "statistics": {"error_sum": 10, "pixels": 10}},
            {"value": 4, "statistics": {"error_sum": 120, "pixels": 30}},
        ]
        self.assertEqual(report.aggregate("optical-flow", flow), 130 / 40)
        self.assertEqual(report.aggregate("depth", flow), 2.5)

    def test_people_are_pooled_like_trackeval(self):
        if REFERENCES is None:
            self.skipTest("the evaluator sources cannot be downloaded")
        from code_vision.bench.protocol_metrics import ProtocolMetrics
        from code_vision.bench.protocol_settings import settings_template

        rng, records = np.random.default_rng(1), []
        for _ in range(4):
            tp, fn, fp = (rng.integers(0, 500, 19).astype(float) for _ in range(3))
            hota = {
                k: rng.random(19).tolist()
                for k in ("AssA", "AssRe", "AssPr", "LocA", "HOTA", "DetA", "DetRe", "DetPr", "OWTA")
            }
            hota.update(
                HOTA_TP=tp.tolist(),
                HOTA_FN=fn.tolist(),
                HOTA_FP=fp.tolist(),
                **{"HOTA(0)": 0.0, "LocA(0)": 0.0, "HOTALocA(0)": 0.0},
            )
            identity = {"IDTP": 1, "IDFN": 1, "IDFP": 1, "IDR": 0.5, "IDP": 0.5, "IDF1": 0.5}
            records.append({"value": 0, "auxiliary": {}, "statistics": {"hota": hota, "identity": identity}})
        official = ProtocolMetrics(REFERENCES, settings_template(["V03"])["protocols"]).aggregate("V03", records)[
            "value"
        ]
        self.assertAlmostEqual(report.aggregate("multi-object-tracking", records), official, places=12)

    def test_first_attempt_failures_and_lost_trials(self):
        a, b, c, d = ("repetition-counting__" + x for x in "abcd")
        job = self.job(
            (a, self.count_score(a, 9), "2026-01-02", {}),
            (a, self.count_score(a, 1), "2026-01-01", {}),
            (
                b,
                self.count_score(b, 3, False),
                "2026-01-01",
                {"exception_info": {"exception_type": "ApiInternalServerError"}},
            ),
            (c, None, "2026-01-01", {"exception_info": {"exception_type": "EnvironmentStartTimeoutError"}}),
            (d, None, "2026-01-01", {}),
            (d, self.count_score(d, 2), "2026-01-03", {}),
        )
        code, text = self.run_report(job, "--json", job / "t.json")
        self.assertEqual(code, 0, text)
        self.assertIn(c + ": EnvironmentStartTimeoutError", text)
        self.assertNotIn(d + ":", text)
        self.assertIn("more than once", text)
        self.assertNotIn("Paper", text)
        [system] = json.loads((job / "t.json").read_text())
        [row] = system["rows"]
        self.assertEqual(
            (row["scored"], row["total"], row["delivered"], row["score"], row["paper_agent"]), (3, 24, 2, 2.0, None)
        )

    def test_how_to_run_again(self):
        """The command is given only if it cannot remove a trial that has a score."""
        a, b, key = (
            "depth__a",
            "repetition-counting__b",
            {"exception_info": {"exception_type": "AgentAuthenticationError"}},
        )
        job = self.job((a, None, "2026", key), (b, self.count_score(b, 1), "2026", {}))
        self.assertIn(f"again: harbor job resume -p {job} -f AgentAuthenticationError\n", self.run_report(job)[1])
        for extra in ({}, key):
            job = self.job((a, None, "2026", key), (a, None, "2026", extra), (b, self.count_score(b, 1), "2026", extra))
            self.assertNotIn("harbor job resume", self.run_report(job)[1])

    def test_open_hosts_that_lead_to_answers_are_named(self):
        def report(name, agent=(), environment=(), log="", system="a"):
            config = {
                "agent": {"extra_allowed_hosts": list(agent)},
                "environment": {"extra_allowed_hosts": list(environment)},
            }
            job = self.job(
                (
                    name,
                    {**self.count_score(name, 0), "task": name.split("__")[0]},
                    "2026",
                    {"config": config, "agent_info": {"name": system}},
                )
            )
            next(job.glob("*__*")).joinpath("trial.log").write_text(log)
            self.run_report(job, "--json", job / "t.json")
            return json.loads((job / "t.json").read_text())[0]["opened_answer_hosts"]

        gemini = (
            "Allowlisting inference host 'generativelanguage.googleapis.com' for agent 'gemini-cli' from a best guess"
        )
        self.assertEqual(
            report("point-tracking__x", log=gemini), {"generativelanguage.googleapis.com": ["point-tracking"]}
        )
        self.assertEqual(report("depth__x", log=gemini, environment=["github.com"]), {})
        self.assertEqual(
            report("moment-retrieval__x", environment=["pypi.org", "nodejs.org"]), {"pypi.org": ["moment-retrieval"]}
        )
        self.assertEqual(report("depth__x", agent=["*.hf.co", "nothf.co"]), {"*.hf.co": ["depth"]})
        self.assertEqual(report("depth__x", agent=["huggingface.co"], system="oracle"), {})

    def test_complete_task_shows_the_paper(self):
        names = [f"repetition-counting__{i}" for i in range(24)]
        code, text = self.run_report(self.job(*((n, self.count_score(n, 1), "2026", {}) for n in names)))
        self.assertEqual(code, 0)
        self.assertRegex(text, r"repetition-counting +normalized_MAE ↓ +24/24 +24 +1\.0000 +2\.6425 +0\.8262")
        self.assertNotIn("Not every input", text)

    def test_nothing_scored(self):
        self.assertEqual(self.run_report(self.job(("depth__x", None, "2026", {})))[0], 2)
        self.assertEqual(self.run_report(FOLDER)[0], 1)

    def test_check_job(self):
        name = "repetition-counting__a"
        score = {**self.count_score(name, 0.0), "reward": 1.0, "metric": "normalized_MAE", "reason": None}
        job, values = self.job((name, score, "2026", {})), FOLDER / "values.csv"
        values.write_text(f"name,metric,value\n{name},normalized_MAE,0.0\n")

        def check(expect, reward):
            next(job.glob("*/verifier")).joinpath("reward.json").write_text(json.dumps(reward))
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ADAPTER / "check_job.py"),
                    str(job),
                    "--expect",
                    expect,
                    "--oracle-values",
                    str(values),
                ],
                capture_output=True,
                text=True,
            ).returncode

        good = {"reward": 1.0, "valid": 1, "normalized_MAE": 0.0}
        self.assertEqual(
            [check("oracle", good), check("nop", good), check("oracle", {**good, "reward": 0.5})], [0, 1, 1]
        )


if __name__ == "__main__":
    unittest.main()
