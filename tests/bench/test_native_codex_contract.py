"""Native-specific contract checks without any model or expert requests."""

import asyncio, json, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from code_vision.bench.config import harness_for
from code_vision.bench.common import Invalid
from code_vision.bench.fixtures import make_samples
from code_vision.bench.manifest import Sample
from code_vision.bench.native_codex import seal_work, validate_work, run_native_trial


class NativeContracts(unittest.TestCase):
    def test_native_mode_keeps_official_tools_and_rejects_formal(self):
        config = {"agent_system": "codex-cli", "native_codex_workspace": True, "mode": "development"}
        h = harness_for(config)
        self.assertTrue(h["builtin_shell"] and h["builtin_view_image"])
        with self.assertRaises(Invalid):
            harness_for({**config, "mode": "formal"})
        with self.assertRaises(Invalid):
            harness_for({**config, "agent_system": "inspect-ai"})

    def test_formal_refused_before_qualification(self):
        for causal, mode in [(True, "formal"), (False, "formal")]:
            with self.assertRaises(Invalid):
                asyncio.run(run_native_trial(SimpleNamespace(causal=causal, config={"mode": mode})))

    def test_causal_stream_reveals_only_committed_prefix_and_rejects_rewrite(self):
        from code_vision.bench.native_causal import CausalStream, CLIENT

        compile(CLIENT, "native_stream.py", "exec")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sample = Sample(make_samples(root / "data", ["V02"])[0])
            directory = root / "client"
            (directory / "inputs").mkdir(parents=True)
            (directory / "work").mkdir()
            operations = []
            ledger = SimpleNamespace(check_active=lambda *a: None, complete_operation=lambda *a: None)

            def operation(*args):
                operations.append(args)
                return ("commit:" + str(len(operations)), None)

            trial = SimpleNamespace(
                root=root / "trial",
                sample=sample,
                job="test",
                owner="test",
                causal=True,
                ledger=ledger,
                _operation=operation,
                limits={"code_file_bytes": 100000},
            )
            stream = CausalStream(trial, directory)
            frames = sample.manifest["frames"]
            box = {"box": [1, 2, 4, 5]}
            self.assertEqual(len(list((directory / "task/frames").iterdir())), 1)
            with self.assertRaises(Invalid):
                stream.commit(1, box)
            with self.assertRaises(Invalid):
                stream.commit(0, {"box": [0, 0, -1, 2]})
            self.assertEqual(stream.cursor, 0)
            self.assertFalse((directory / "task" / frames[1]["path"]).exists())
            first = stream.commit(0, box)
            self.assertEqual(first["view"]["current_frame"], 1)
            self.assertTrue((directory / "task" / frames[1]["path"]).exists())
            with self.assertRaises(Invalid):
                stream.commit(0, {"box": [2, 2, 4, 5]})
            self.assertEqual(stream.commit(0, box)["view"]["current_frame"], 1)
            for i in range(1, len(frames)):
                result = stream.commit(i, box)
            self.assertTrue(result["finished"])
            self.assertFalse(result["view"]["frames"])
            work = directory / "work"
            (work / "prediction.json").write_text(json.dumps(result["prediction"]))
            self.assertEqual(stream.verify(work)["frames_committed"], len(frames))
            wrong = result["prediction"]
            wrong["boxes"][0]["box"][0] = 99
            (work / "prediction.json").write_text(json.dumps(wrong))
            with self.assertRaises(Invalid):
                stream.verify(work)

    def test_full_dense_output_required_and_seal_is_independent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sample = Sample(make_samples(root / "data", ["V06"])[0])
            work = root / "work"
            work.mkdir()
            trial = SimpleNamespace(
                root=root / "trial",
                sample=sample,
                job="test",
                config={"code_revision": "test"},
                limits={"work_bytes": 2**20, "code_file_bytes": 100000},
            )
            trial.root.mkdir()
            rows = []
            for frame in sample.manifest["frames"]:
                name = f"depth-{frame['index']}.npy"
                np.save(work / name, np.ones((24, 32), dtype=np.float32))
                rows.append({"frame": frame["index"], "path": name})
            (work / "prediction.json").write_text(json.dumps({"unit": "m", "depths": rows[:-1]}))
            with self.assertRaises(Invalid):
                seal_work(trial, work)
            self.assertFalse((trial.root / "submission-seal.json").exists())
            (work / "prediction.json").write_text(json.dumps({"unit": "m", "depths": rows}))
            result = seal_work(trial, work)
            self.assertTrue(result["submitted"])
            before = (trial.root / "submission/depth-0.npy").read_bytes()
            np.save(work / "depth-0.npy", np.full((24, 32), 2, dtype=np.float32))
            self.assertEqual(before, (trial.root / "submission/depth-0.npy").read_bytes())
            self.assertIsNone(result["quality_feedback"])

    def test_workspace_symlink_not_accepted_as_prediction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sample = Sample(make_samples(root / "data", ["V08"])[0])
            work = root / "work"
            work.mkdir()
            (root / "outside.json").write_text('{"count":3}')
            (work / "prediction.json").symlink_to(root / "outside.json")
            trial = SimpleNamespace(sample=sample, limits={"work_bytes": 2**20, "code_file_bytes": 100000})
            with self.assertRaises(Invalid):
                validate_work(trial, work)


if __name__ == "__main__":
    unittest.main(verbosity=2)
