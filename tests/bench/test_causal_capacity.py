"""Longer real OS-isolated causal programs; no model or GPU inference."""

import asyncio
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

from code_vision.bench.campaign import open_campaign, prepare
from code_vision.bench.common import LimitReached, digest, load_json, tree_manifest, write_json
from code_vision.bench.fixtures import demo_config, make_samples
from code_vision.bench.trial import CpuPool, Trial


PROGRAM = """import json, os
from pathlib import Path
root=Path(os.environ['AVB_INPUT']); work=Path(os.environ['AVB_WORK'])
s=json.loads((root/'input.json').read_text()); frame=s['frames'][0]['index']
assert len(s['frames'])==1
assert len(list((root/'frames').iterdir()))==1
saved=work/'state.json'
n=json.loads(saved.read_text())['next'] if saved.exists() else 0
assert n==frame
saved.write_text(json.dumps({'next':n+1}))
(work/'prediction.json').write_text(json.dumps({'box':s['inputs']['initial_box']}))
"""


class CausalCapacityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def trial(self, count=120, artifact_bytes=None):
        path = Path(make_samples(self.root / "data", ["V02"])[0])
        manifest = load_json(path)
        last = manifest["frames"][-1]
        for index in range(3, count):
            name = f"frames/{index:05d}.png"
            shutil.copyfile(path.parent / last["path"], path.parent / name)
            manifest["frames"].append({**last, "index": index, "path": name, "timestamp_s": index / 5})
        write_json(path, manifest)
        config = demo_config(arms=["native"])
        config["limits"]["lease_seconds"] = 120
        if artifact_bytes:
            config["limits"]["trial_artifact_bytes"] = artifact_bytes
        prepare(self.root / "campaign", config, [str(path)])
        _, ledger, samples = open_campaign(self.root / "campaign")
        job = ledger.store.jobs(ledger.campaign)[0]["id"]
        ledger.claim(job, "test")
        trial = Trial(self.root / "campaign", ledger, job, "test", next(iter(samples.values())), CpuPool(1))
        trial.initial_message()
        return trial

    def test_complete_120_frames_no_future_access_or_quadratic_rescan(self):
        trial = self.trial()
        original, full_scans = trial._artifact_bytes, []

        def measured(path):
            if Path(path) == trial.root:
                full_scans.append(1)
            return original(path)

        with patch.object(trial, "_artifact_bytes", side_effect=measured):
            result = asyncio.run(trial.invoke("execute", code=PROGRAM))
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["cursor"], 120)
        self.assertEqual(result["execution_count"], 120)
        self.assertLessEqual(len(full_scans), 2)
        self.assertEqual(trial.cursor(), 120)
        self.assertEqual(trial.ledger.summary()["usage"]["agent_calls"], 0)

    def test_interrupted_causal_program_preserves_prefix_on_resume(self):
        trial = self.trial(count=30)
        original = trial._run_code

        def interrupt(operation, frame, *args):
            if frame == 10:
                raise LimitReached("Injected controller interruption")
            return original(operation, frame, *args)

        with patch.object(trial, "_run_code", side_effect=interrupt), self.assertRaises(LimitReached):
            asyncio.run(trial.invoke("execute", code=PROGRAM))
        self.assertEqual(trial.cursor(), 10)
        prefix = {str(i): digest(tree_manifest(trial.root / "causal" / str(i))) for i in range(10)}
        resumed = Trial(self.root / "campaign", trial.ledger, trial.job, trial.owner, trial.sample, CpuPool(1))
        result = asyncio.run(resumed.invoke("execute", code=PROGRAM))
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["execution_count"], 20)
        self.assertEqual(prefix, {str(i): digest(tree_manifest(trial.root / "causal" / str(i))) for i in range(10)})

    def test_artifact_limit_stops_before_committing_over_budget_frame(self):
        trial = self.trial(count=30, artifact_bytes=12000)
        with self.assertRaises(LimitReached):
            asyncio.run(trial.invoke("execute", code=PROGRAM))
        self.assertLess(trial.cursor(), 30)
        self.assertFalse((trial.root / "submission-seal.json").exists())
        self.assertEqual(trial.ledger.summary()["usage"]["agent_calls"], 0)

    def test_trusted_staging_is_separate_but_program_time_still_stops_execution(self):
        trial = self.trial(count=6)
        original = trial._run_code
        calls = []

        def slow_staging(operation, frame, *args):
            time.sleep(0.05)
            result = original(operation, frame, *args)
            # Controlled accounted process time makes this a deterministic
            # budget test, independent of the host's process startup speed.
            result["wall_seconds"] = 0.6
            calls.append(frame)
            return result

        with (
            patch.object(trial, "_run_code", side_effect=slow_staging),
            patch.object(trial, "_remaining_code", return_value=1.0),
        ):
            result = asyncio.run(trial.invoke("execute", code=PROGRAM))
        self.assertFalse(result["valid"])
        self.assertEqual(calls, [0, 1])
        self.assertEqual(result["cursor"], 2)
        self.assertAlmostEqual(result["isolated_code_seconds"], 1.2)


if __name__ == "__main__":
    unittest.main()
