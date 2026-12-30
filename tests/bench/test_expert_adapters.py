"""Numeric/causal/safe-loading checks; never instantiate a learned visual model."""

import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import types

import numpy as np

from code_vision.bench.common import load_json

DEPLOY = Path(__file__).resolve().parents[2] / "src/code_vision/specialists"


def module(name):
    # Adapters have one adjacent reviewed helper, as in their deployed bundles.
    sys.path.insert(0, str(DEPLOY))
    try:
        spec = importlib.util.spec_from_file_location("avb_test_" + name, DEPLOY / (name + ".py"))
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        return loaded
    finally:
        sys.path.remove(str(DEPLOY))


class ExpertNumericChecks(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_referformer_only_discards_identical_nonpersistent_position_ids(self):
        import torch

        model = torch.nn.Module()
        model.weight = torch.nn.Parameter(torch.ones(2))
        model.text_encoder = torch.nn.Module()
        model.text_encoder.embeddings = torch.nn.Module()
        model.text_encoder.embeddings.register_buffer("position_ids", torch.arange(8)[None], persistent=False)
        state = {**model.state_dict(), "text_encoder.embeddings.position_ids": torch.arange(8)[None]}
        loader = module("run_referformer").load_state
        self.assertEqual(loader(model, state), ["text_encoder.embeddings.position_ids"])
        with self.assertRaises(ValueError):
            loader(model, {**state, "text_encoder.embeddings.position_ids": torch.ones((1, 8), dtype=torch.int64)})
        del state["weight"]
        with self.assertRaises(RuntimeError):
            loader(model, state)

    def test_referformer_windows_cover_first_middle_and_tail_once(self):
        windows = module("run_referformer").windows
        for count in [1, 35, 36, 37, 82, 1203]:
            chunks = windows(count)
            self.assertEqual([i for chunk in chunks for i in chunk], list(range(count)))
            self.assertTrue(all(0 < len(chunk) <= 36 for chunk in chunks))

    def test_ivac_full_span_padding_and_author_axis_convention(self):
        adapter = module("run_ivac")
        self.assertEqual(adapter.sampled_indices(128), list(range(1, 128, 2)))
        self.assertEqual(adapter.sampled_indices(3)[:4], [0, 1, 2, 2])
        self.assertEqual(adapter.sampled_indices(900)[-1], 899)
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        image[:, 10, 0] = 255
        transformed = adapter.preprocess([image] * 64)
        self.assertEqual(transformed.shape, (1, 3, 64, 224, 224))
        self.assertAlmostEqual(float(transformed[0, 0, 0, 10, 20]), (255 - 123.675) / 58.395, places=5)
        self.assertAlmostEqual(float(transformed[0, 0, 0, 20, 10]), -123.675 / 58.395, places=5)

    def test_droid_camera_to_world_and_complete_timestamp_coverage(self):
        adapter = module("run_droid")
        frames = [{"timestamp_s": 1.0}, {"timestamp_s": 1.1}]
        trajectory = [[1, 2, 3, 0, 0, 0, 1], [4, 5, 6, 0, 0, 2**-0.5, 2**-0.5]]
        rows = adapter.pose_rows(trajectory, frames)
        np.testing.assert_allclose(np.asarray(rows[0]["matrix"])[:3, 3], [1, 2, 3])
        np.testing.assert_allclose(
            np.asarray(rows[1]["matrix"])[:3, :3], [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12
        )
        self.assertEqual([r["timestamp_s"] for r in rows], [1.0, 1.1])
        for bad in [trajectory[:1], [[0] * 7] * 2, [[float("nan")] * 7] * 2]:
            with self.assertRaises(ValueError):
                adapter.pose_rows(bad, frames)

    def test_diffmot_detector_coordinates_confidence_and_empty_frame(self):
        adapter = module("run_diffmot")
        rows = adapter.detection_rows([[20, 40, 60, 100, 0.8, 0.5, 0]], 2)
        np.testing.assert_allclose(rows, [[10, 20, 20, 30, 0.4]])
        self.assertEqual(adapter.detection_rows(None, 2).shape, (0, 5))
        with self.assertRaises(ValueError):
            adapter.detection_rows([[0, 0, 0, 0, 1, 1, 0]], 1)
        with self.assertRaises(ValueError):
            adapter.detection_rows([[0, 0, 1, 1, 1, 1, 3]], 1)

    def test_expert_causal_commit_must_precede_next_reveal(self):
        from code_vision.bench.fixtures import make_samples

        helper = module("expert_adapter")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = Path(make_samples(root / "inputs", ["V02"])[0])
            ctx = helper.Context.__new__(helper.Context)
            ctx.sample_path, ctx.sample = path, load_json(path)
            ctx.sample_sha256 = helper.digest(ctx.sample)
            ctx.output = root / "output"
            ctx.output.mkdir()
            ctx.causal, ctx.next_frame, ctx.revealed = True, 0, None
            with self.assertRaises(ValueError):
                ctx.rgb(1)
            ctx.rgb(0)
            with self.assertRaises(ValueError):
                ctx.rgb(1)
            ctx.commit_frame(0, {"box": [4, 5, 7, 8]})
            ctx.rgb(1)
            with self.assertRaises(ValueError):
                ctx.commit_frame(0, {"box": [1, 1, 1, 1]})
            self.assertEqual(load_json(ctx.output / "causal-commits/0.json")["prediction"]["box"], [4, 5, 7, 8])


class SafeCheckpointChecks(unittest.TestCase):
    @classmethod
    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("Run in the separate CPU scorer environment for tiny tensor-loading checks")
        cls.torch = torch

    def test_namespace_metadata_and_strict_tensor_dictionary_without_unsafe_fallback(self):
        helper = module("expert_adapter")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiny.pt"
            self.torch.save({"args": argparse.Namespace(seed=42), "net": {"module.weight": self.torch.ones(2)}}, path)
            state = helper.tensor_state(path, "net", strip_data_parallel=True)
            self.assertEqual(list(state), ["weight"])
            self.torch.save({"net": {"weight": "not a tensor"}}, path)
            with self.assertRaises(ValueError):
                helper.tensor_state(path, "net")
            self.torch.save({"net": {"module.a": self.torch.ones(1), "b": self.torch.ones(1)}}, path)
            with self.assertRaises(ValueError):
                helper.tensor_state(path, "net", strip_data_parallel=True)

    def test_mixformer_training_metadata_requires_explicit_inert_profile(self):
        helper = module("expert_adapter")
        names = ["lib", "lib.train", "lib.train.admin", "lib.train.admin.stats"]
        modules = {name: types.ModuleType(name) for name in names}
        metadata = type("AverageMeter", (), {"__module__": names[-1]})
        modules[names[-1]].AverageMeter = metadata
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, modules):
            path = Path(temporary) / "original.pt"
            value = metadata()
            value.history = [1, 2, 3]
            self.torch.save({"stats": value, "net": {"weight": self.torch.arange(4)}}, path)
            with self.assertRaises(Exception):
                helper.tensor_state(path, "net")
            result = helper.tensor_state(path, "net", metadata_profile="mixformer2-training-v1")
            self.assertTrue(self.torch.equal(result["weight"], self.torch.arange(4)))
            unknown = type("UnreviewedContainer", (), {"__module__": names[-1]})
            modules[names[-1]].UnreviewedContainer = unknown
            self.torch.save({"stats": unknown(), "net": {"weight": self.torch.ones(1)}}, path)
            with self.assertRaisesRegex(ValueError, "Unreviewed"):
                helper.tensor_state(path, "net", metadata_profile="mixformer2-training-v1")


if __name__ == "__main__":
    unittest.main()
