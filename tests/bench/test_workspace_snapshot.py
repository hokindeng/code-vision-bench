"""Exact state recovery and real isolated causal execution without model calls."""

import asyncio
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

from code_vision.bench.common import Invalid, LimitReached, digest, file_hash, load_json, tree_manifest, write_json
from code_vision.bench.workspace_snapshot import CHUNK_BYTES, WorkspaceStore
from code_vision.bench.trial import Trial
import test_causal_capacity as causal_fixtures

PROGRAM = causal_fixtures.PROGRAM


class WorkspaceSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.store = WorkspaceStore(self.root / "objects")

    def capture(self, name="snapshot.json"):
        path = self.root / name
        result = self.store.capture(self.work, path)
        return path, result

    def test_exact_files_empty_directories_and_shared_chunks_round_trip(self):
        (self.work / "nested/empty").mkdir(parents=True)
        (self.work / "empty-file").write_bytes(b"")
        (self.work / "nested/state.bin").write_bytes(b"a" * CHUNK_BYTES * 3 + b"first")
        (self.work / "nested/state.bin").chmod(0o640)
        original_mtime = (self.work / "nested/state.bin").stat().st_mtime_ns
        first, receipt = self.capture()
        before = tree_manifest(self.work)
        (self.work / "nested/state.bin").write_bytes(b"a" * CHUNK_BYTES * 3 + b"second")
        second, updated = self.capture("second.json")
        self.assertLess(updated["new_object_bytes"], 100)
        fresh = WorkspaceStore(self.store.root)
        fresh.restore(first, receipt["snapshot_sha256"], self.root / "restored")
        self.assertEqual(tree_manifest(self.root / "restored"), before)
        self.assertTrue((self.root / "restored/nested/empty").is_dir())
        self.assertEqual((self.root / "restored/nested/state.bin").stat().st_mode & 0o777, 0o640)
        self.assertEqual((self.root / "restored/nested/state.bin").stat().st_mtime_ns, original_mtime)
        self.assertEqual(
            fresh.verify(second, updated["snapshot_sha256"])["workspace_sha256"], digest(tree_manifest(self.work))
        )

    def test_cached_object_tampering_and_snapshot_tampering_are_rejected(self):
        (self.work / "state").write_bytes(b"original" * 1000)
        path, receipt = self.capture()
        value = self.store.verify(path, receipt["snapshot_sha256"])
        key = value["files"]["state"]["chunks"][0]
        target = self.store._path(key)
        original = target.read_bytes()
        target.write_bytes(zlib.compress(b"changed" * 1000))
        with self.assertRaises(Invalid):
            self.store.verify(path, receipt["snapshot_sha256"])
        target.write_bytes(original)
        value["files"]["state"]["sha256"] = "0" * 64
        value["workspace_sha256"] = digest({"state": {k: value["files"]["state"][k] for k in ("sha256", "bytes")}})
        write_json(path, value)
        with self.assertRaises(Invalid):
            self.store.verify(path, receipt["snapshot_sha256"])
        with self.assertRaises(Invalid):
            self.store.verify(path, file_hash(path))

    def test_symlinks_traversal_and_oversized_compressed_object_are_rejected(self):
        (self.work / "link").symlink_to(self.root / "elsewhere")
        with self.assertRaises(Invalid):
            self.capture()
        (self.work / "link").unlink()
        (self.work / "safe").write_bytes(b"x")
        path, receipt = self.capture()
        value = load_json(path)
        value["directories"] = ["../escape"]
        write_json(path, value)
        with self.assertRaises(Invalid):
            self.store.restore(path, file_hash(path), self.root / "restored")
        raw = b"x" * (CHUNK_BYTES + 1)
        key = hashlib.sha256(raw).hexdigest()
        target = self.store._path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zlib.compress(raw))
        with self.assertRaises(Invalid):
            self.store._read(key)


class CompactCausalTests(unittest.TestCase):
    setUp = causal_fixtures.CausalCapacityTests.setUp

    def trial(self, count=30, artifact_bytes=None):
        trial = causal_fixtures.CausalCapacityTests.trial(self, count=count, artifact_bytes=artifact_bytes)
        # This fixture has no provider or frozen deployed campaign; opt in
        # before any isolated execution and before writing any committed frame.
        trial.config["causal_workspace_storage"] = "chunked-zlib-v1"
        return trial

    def test_large_logical_timeline_fits_compact_artifact_envelope(self):
        trial = self.trial(count=30, artifact_bytes=1_500_000)
        program = PROGRAM + "\n(work/'state.bin').write_bytes(b'x'*524288 + bytes([frame]))\n"
        observed = []
        gate = trial._disk_gate

        def measured(*args, **kwargs):
            if "known_used_bytes" in kwargs:
                observed.append(kwargs["known_used_bytes"])
            return gate(*args, **kwargs)

        with patch.object(trial, "_disk_gate", side_effect=measured):
            result = asyncio.run(trial.invoke("execute", code=program))
        self.assertTrue(result["valid"])
        self.assertEqual(trial.cursor(), 30)
        self.assertEqual(observed[-1], trial._artifact_bytes(trial.root))
        self.assertLess(trial._artifact_bytes(trial.root), 1_500_000)
        self.assertEqual(len(list((trial.root / "causal").glob("*/work"))), 1)
        snapshot = trial.root / "causal/7/workspace-snapshot.json"
        receipt = load_json(trial.root / "causal/7/commit.json")
        trial.workspace_store.restore(snapshot, receipt["workspace_snapshot_sha256"], self.root / "frame7")
        self.assertEqual((self.root / "frame7/state.bin").read_bytes(), b"x" * 524288 + b"\x07")
        self.assertEqual(trial.ledger.summary()["usage"]["agent_calls"], 0)

    def test_recovery_uses_exact_snapshot_after_current_raw_state_is_absent(self):
        trial = self.trial(count=20)
        original = trial._run_code

        def interrupted(operation, frame, *args):
            if frame == 10:
                raise LimitReached("Injected stop after previous scratch was retired")
            return original(operation, frame, *args)

        with patch.object(trial, "_run_code", side_effect=interrupted), self.assertRaises(LimitReached):
            asyncio.run(trial.invoke("execute", code=PROGRAM))
        self.assertFalse((trial.root / "causal/9/work").exists())
        prefix = {i: file_hash(trial.root / "causal" / str(i) / "commit.json") for i in range(10)}
        resumed = Trial(trial.root.parents[1], trial.ledger, trial.job, trial.owner, trial.sample, trial.cpu_pool)
        result = asyncio.run(resumed.invoke("execute", code=PROGRAM))
        self.assertTrue(result["valid"])
        self.assertEqual(result["execution_count"], 10)
        self.assertEqual(prefix, {i: file_hash(trial.root / "causal" / str(i) / "commit.json") for i in range(10)})


if __name__ == "__main__":
    unittest.main()
