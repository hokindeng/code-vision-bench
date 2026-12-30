"""Complete temporal preparation and restricted feature-weight loading."""

import importlib.util
import io
import json
from pathlib import Path
import pickle
import shutil
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from test_expert_adapters import module


class TemporalPreparationChecks(unittest.TestCase):
    def test_source_selection_does_not_depend_on_annotation_values(self):
        adapter = module("export_qvhighlights")
        rows = [{"qid": i, "vid": "video-" + str(i // 2), "relevant_windows": [[i, i + 1]]} for i in range(10)]
        first = adapter.select_members(rows, "fixed-seed", 3)
        changed = [{**row, "relevant_windows": [[100, 200]], "saliency_scores": [999]} for row in reversed(rows)]
        self.assertEqual(adapter.select_members(changed, "fixed-seed", 3), first)
        self.assertEqual(len({row["vid"] for row in first}), 3)
        with self.assertRaises(ValueError):
            adapter.select_members(rows + rows[:1], "fixed-seed", 3)

    def test_streamed_full_archive_identity_duplicate_and_missing_members(self):
        adapter, helper = module("export_qvhighlights"), module("expert_adapter")
        for mode in ("valid", "duplicate", "missing", "changed_hash"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                archive, annotations = root / "videos.tar.gz", root / "annotations.jsonl"
                annotations.write_text(json.dumps({"qid": 1, "vid": "video-a", "query": "an action"}) + "\n")
                with tarfile.open(archive, "w:gz") as stream:
                    names = ["original/video-a.mp4", "original/unselected.mp4"]
                    if mode == "duplicate":
                        names.append("other/video-a.mp4")
                    if mode == "missing":
                        names = ["original/unselected.mp4"]
                    for name in names:
                        info = tarfile.TarInfo(name)
                        info.size = 128
                        stream.addfile(info, io.BytesIO(b"x" * 128))
                plan = {
                    "schema": "avb.qv-source-export.v1",
                    "archive": str(archive),
                    "archive_bytes": archive.stat().st_size,
                    "archive_sha256": helper.file_hash(archive),
                    "annotations": str(annotations),
                    "annotations_sha256": helper.file_hash(annotations),
                    "members": [{"qid": 1, "vid": "video-a"}],
                    "maximum_output_bytes": 1024,
                    "reserve_free_bytes": 1024,
                    "deadline_epoch": time.time() + 30,
                }
                if mode == "changed_hash":
                    plan["archive_sha256"] = "0" * 64
                if mode == "valid":
                    first = adapter.export(plan, root / "output")
                    self.assertTrue(first["archive_verified"])
                    self.assertEqual(adapter.export(plan, root / "output"), first)
                    self.assertEqual(list((root / "output/videos").iterdir()), [root / "output/videos/video-a.mp4"])
                else:
                    with self.assertRaises(ValueError):
                        adapter.export(plan, root / "output")
                    self.assertFalse((root / "output/export-seal.json").exists())

    def test_public_pts_survive_ffmpeg_sampling(self):
        adapter, helper = module("run_cg_detr"), module("expert_adapter")
        binary = shutil.which("ffmpeg")
        self.assertIsNotNone(binary, "Full feature preparation acceptance requires the pinned FFmpeg runtime")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copy2(Path(binary).resolve(), root / "ffmpeg")
            (root / "auxiliary-lock.json").write_text(
                json.dumps({"assets": {"ffmpeg": {"path": "ffmpeg", "sha256": helper.file_hash(root / "ffmpeg")}}})
            )
            (root / "output").mkdir()
            frames = []
            for i, color in enumerate((10, 60, 120)):
                path = root / f"{i}.png"
                Image.fromarray(np.full((16, 16, 3), color, dtype=np.uint8)).save(path)
                frames.append(
                    {
                        "path": path.name,
                        "sha256": helper.file_hash(path),
                        "height": 16,
                        "width": 16,
                        "timestamp_s": 10 + i / 10,
                    }
                )
            context = SimpleNamespace(
                root=root,
                output=root / "output",
                sample_path=root / "sample.json",
                sample={"frames": frames, "inputs": {"duration_s": 0.3}},
            )
            path, count = adapter.render_rgb(context, 10, "sample")
            self.assertEqual(count, 3)
            pixels = np.fromfile(path, dtype=np.uint8).reshape(3, 224, 224, 3)
            np.testing.assert_array_equal(pixels[:, 0, 0, 0], [10, 60, 120])

    def test_expired_source_recovery_preserves_full_members_and_checks_partial_bytes(self):
        adapter, helper = module("export_qvhighlights"), module("expert_adapter")
        for mode in ("valid", "changed_prefix", "changed_selection", "changed_receipt", "missing_complete"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                prior = root / "prior"
                (prior / "videos").mkdir(parents=True)
                archive, annotations = root / "videos.tar.gz", root / "annotations.jsonl"
                members = [{"qid": i, "vid": name} for i, name in enumerate(["video-a", "video-b"])]
                payloads = {"video-a": b"abcdef" * 1000, "video-b": b"ghijkl" * 1000}
                annotations.write_text("".join(json.dumps(row) + "\n" for row in members))
                with tarfile.open(archive, "w:gz") as tar:
                    for name, raw in payloads.items():
                        info = tarfile.TarInfo("source/" + name + ".mp4")
                        info.size = len(raw)
                        tar.addfile(info, io.BytesIO(raw))
                old = {
                    "schema": "avb.qv-source-export.v1",
                    "archive": str(archive),
                    "archive_bytes": archive.stat().st_size,
                    "archive_sha256": helper.file_hash(archive),
                    "annotations": str(annotations),
                    "annotations_sha256": helper.file_hash(annotations),
                    "members": members,
                    "maximum_output_bytes": 20000,
                    "reserve_free_bytes": 1,
                    "deadline_epoch": time.time() - 10,
                }
                plan_path = root / "old-plan.json"
                plan_path.write_text(json.dumps(old))
                identity = {"plan_sha256": helper.digest(old), "exporter_sha256": "0" * 64}
                (prior / "export-intent.json").write_text(json.dumps({"identity": identity}))
                (prior / "extraction-progress.json").write_text(
                    json.dumps({"identity": identity, "completed_videos": ["video-a"]})
                )
                (prior / "videos/video-a.mp4").write_bytes(payloads["video-a"])
                (prior / "videos/video-b.mp4").write_bytes(payloads["video-b"][:123])
                recovery = {
                    "schema": "avb.qv-source-recovery.v1",
                    "prior_output": str(prior),
                    "prior_plan": str(plan_path),
                    "prior_plan_sha256": helper.file_hash(plan_path),
                    "prior_intent_sha256": helper.file_hash(prior / "export-intent.json"),
                    "prior_progress_sha256": helper.file_hash(prior / "extraction-progress.json"),
                }
                plan = {**old, "deadline_epoch": time.time() + 30}
                if mode == "changed_prefix":
                    (prior / "videos/video-b.mp4").write_bytes(b"x" * 123)
                if mode == "changed_selection":
                    plan["members"] = members[:1]
                if mode == "changed_receipt":
                    recovery["prior_progress_sha256"] = "0" * 64
                if mode == "missing_complete":
                    (prior / "videos/video-a.mp4").unlink()
                before = {str(p.relative_to(prior)): helper.file_hash(p) for p in prior.rglob("*") if p.is_file()}
                if mode == "valid":
                    result = adapter.export(plan, root / "recovered", recovery=recovery)
                    self.assertTrue(result["archive_verified"])
                    self.assertEqual(result["recovery"]["validated_previous_complete_videos"], 1)
                    self.assertEqual(result["recovery"]["validated_previous_bytes"], 6123)
                    self.assertEqual((root / "recovered/videos/video-b.mp4").read_bytes(), payloads["video-b"])
                else:
                    with self.assertRaises(ValueError):
                        adapter.export(plan, root / "recovered", recovery=recovery)
                    self.assertFalse((root / "recovered/export-seal.json").exists())
                self.assertEqual(
                    before, {str(p.relative_to(prior)): helper.file_hash(p) for p in prior.rglob("*") if p.is_file()}
                )

    def test_slowfast_uses_all_blocks_and_author_tail_padding(self):
        function = module("run_cg_detr").slowfast_indices
        rows = function(90, 30, 2)
        self.assertEqual(rows.shape, (2, 32))
        self.assertEqual(rows[0, 0], 0)
        self.assertEqual(rows[1, 0], 60)
        self.assertEqual(rows[1, -1], 89)
        with self.assertRaises(ValueError):
            function(90, 30, 1)

    def test_repaired_version_fills_only_a_partial_last_unit(self):
        final_unit = module("run_cg_detr_repaired").final_unit
        self.assertIsNone(final_unit([0, 2], 4, 2))
        self.assertEqual(final_unit([0, 134.0], 134.033333, 67), 1)
        self.assertEqual(final_unit([0, 130, 130.14, 130.24], 130.28, 65), 2)
        for wrong in (([0], 4, 1), ([0], 4.1, 0), ([0], 4.1, 2)):
            with self.assertRaises(ValueError):
                final_unit(*wrong)

    def test_repaired_version_drops_only_empty_intervals(self):
        valid_windows = module("run_cg_detr_repaired").valid_windows
        self.assertEqual(
            valid_windows([[2, 2, 0.99], [2, 4, 0.5], [2, 6, 0.5]], 5), ([[2, 4, 0.5], [2, 5, 0.5]], [0], [2])
        )
        self.assertEqual(valid_windows([[0, 2, 1.0], [2, 4, 0.25]], 4), ([[0, 2, 1.0], [2, 4, 0.25]], [], []))
        for row in ([0, 0, 1], [4, 2, 0.5], [0, 1, float("nan")], [0, 1, 1.5], [0, float("inf"), 0.6]):
            with self.assertRaises(ValueError):
                valid_windows([row], 4)

    def test_repaired_version_adds_the_missing_tail_frame(self):
        adapter, helper = module("run_cg_detr_repaired"), module("expert_adapter")
        binary = shutil.which("ffmpeg")
        self.assertIsNotNone(binary, "Full feature preparation acceptance requires the pinned FFmpeg runtime")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            shutil.copy2(Path(binary).resolve(), root / "ffmpeg")
            (root / "auxiliary-lock.json").write_text(
                json.dumps({"assets": {"ffmpeg": {"path": "ffmpeg", "sha256": helper.file_hash(root / "ffmpeg")}}})
            )
            (root / "output").mkdir()
            frames = []
            for i, (time_s, color) in enumerate(((0, 10), (2, 60), (4.1, 120))):
                path = root / f"{i}.png"
                Image.fromarray(np.full((16, 16, 3), color, dtype=np.uint8)).save(path)
                frames.append(
                    {
                        "path": path.name,
                        "sha256": helper.file_hash(path),
                        "height": 16,
                        "width": 16,
                        "timestamp_s": time_s,
                    }
                )
            context = SimpleNamespace(
                root=root,
                output=root / "output",
                sample_path=root / "sample.json",
                sample={"frames": frames, "inputs": {"duration_s": 4.2}},
            )
            output = root / "output/clip-input.rgb"
            output.write_bytes(bytes(224 * 224 * 3 * 2))
            adapter.append_tail(context, output, 2, "fps=0.5,scale=224:224,crop=224:224:0:0")
            pixels = np.fromfile(output, dtype=np.uint8).reshape(3, 224, 224, 3)
            self.assertEqual((pixels[1].max(), pixels[2].min(), pixels[2].max()), (0, 120, 120))
            self.assertEqual(json.loads((root / "output/coverage.json").read_text())["extra_frame"], 2)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_numeric_caffe2_loading_rejects_objects_and_missing_trained_weights(self):
        import torch

        adapter = module("run_cg_detr")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.pkl"
            model = torch.nn.Linear(2, 1)
            values = {"weight": np.asarray([[2, 3]], dtype=np.float32), "bias": np.asarray([4], dtype=np.float32)}
            path.write_bytes(pickle.dumps({"blobs": values}, protocol=2))
            self.assertEqual(adapter.slowfast_state(path, model, lambda name: name), [])
            np.testing.assert_array_equal(model.weight.detach().numpy(), [[2, 3]])
            path.write_bytes(pickle.dumps({"blobs": {"weight": values["weight"]}}, protocol=2))
            with self.assertRaisesRegex(ValueError, "missing learned"):
                adapter.slowfast_state(path, model, lambda name: name)
            path.write_bytes(pickle.dumps(SimpleNamespace(blobs=values), protocol=2))
            with self.assertRaisesRegex(ValueError, "Non-numeric"):
                adapter.slowfast_state(path, model, lambda name: name)


if __name__ == "__main__":
    unittest.main()
