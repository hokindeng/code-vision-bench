from __future__ import annotations

import importlib.util
import io
import os
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from code_vision.bench.common import Invalid
from code_vision.bench.provider import authentication_handle
from code_vision.bench.process import offline_command


SPECIALISTS = Path(__file__).resolve().parents[2] / "src/code_vision/specialists"


def module(name):
    spec = importlib.util.spec_from_file_location(name, SPECIALISTS / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


tap = module("export_tapvid")
ref_davis = module("export_ref_davis")


class PreparationTests(unittest.TestCase):
    def test_ref_davis_four_annotators_keep_author_order_and_reject_missing_targets(self):
        sources = [{"bear": {"2": "second " + str(i), "1": "first " + str(i)}} for i in range(4)]
        result = ref_davis.align_expressions(sources, "bear")
        self.assertEqual([result[str(i)]["obj_id"] for i in range(8)], ["1"] * 4 + ["2"] * 4)
        self.assertEqual([result[str(i)]["exp"] for i in range(4)], ["first " + str(i) for i in range(4)])
        del sources[3]["bear"]["2"]
        with self.assertRaisesRegex(ValueError, "never truncate"):
            ref_davis.align_expressions(sources, "bear")

    def test_ref_davis_official_name_alias_and_duplicate_expression_rejection(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "expressions.txt"
            path.write_text('clasic-car 1 "The car in the foreground."\n')
            self.assertEqual(
                ref_davis.parse_expressions(path, "utf-8"), {"classic-car": {"1": "The car in the foreground."}}
            )
            path.write_text('clasic-car 1 "One."\nclassic-car 1 "Two."\n')
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                ref_davis.parse_expressions(path, "utf-8")
            path.write_text('clasic-car 1 "One."\nclassic-car 1 "Two."\nbear 1 "The bear."\n')
            self.assertEqual(ref_davis.parse_expressions(path, "utf-8", {"bear"}), {"bear": {"1": "The bear."}})
            path.write_bytes(b'paragliding-launch 3 \x91strings of a parachute"\n')
            self.assertEqual(
                ref_davis.parse_expressions(path, "latin-1"), {"paragliding-launch": {"3": "strings of a parachute"}}
            )
            path.write_bytes(b'paragliding-launch 3 "unfinished text\n')
            with self.assertRaisesRegex(ValueError, "quoted text"):
                ref_davis.parse_expressions(path, "latin-1")

    def test_numeric_pickle_and_forbidden_global(self):
        expected = {
            "video": np.zeros((3, 2, 2, 3), dtype=np.uint8),
            "points": np.ones((2, 3, 2), dtype=np.float32) / 4,
            "occluded": np.zeros((2, 3), dtype=bool),
        }
        for protocol in (2, 4, 5):
            actual = tap.NumericUnpickler(io.BytesIO(pickle.dumps(expected, protocol=protocol))).load()
            for key in expected:
                np.testing.assert_array_equal(actual[key], expected[key])
        # A malicious GLOBAL must be rejected before REDUCE can execute it.
        with self.assertRaises(ValueError):
            tap.NumericUnpickler(io.BytesIO(b"cos\nsystem\n(S'false'\ntR.")).load()

    def test_full_component_export_and_resume(self):
        example = {
            "video": np.zeros((3, 2, 2, 3), dtype=np.uint8),
            "points": np.ones((2, 3, 2), dtype=np.float32) / 4,
            "occluded": np.array([[True, False, False], [False, True, False]]),
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "davis.zip"
            with zipfile.ZipFile(archive, "w") as target:
                target.writestr(
                    "official/tapvid_davis.pkl", pickle.dumps({f"source-{i}": example for i in range(30)}, protocol=4)
                )
            sha = tap.file_hash(archive)
            out = root / "safe"
            first = tap.export(archive, sha, "davis", out)
            self.assertEqual((len(first["videos"]), first["full_frames"], first["first_queries"]), (30, 90, 60))
            self.assertEqual(tap.export(archive, sha, "davis", out), first)
            self.assertEqual(len(first["files"]), 90)
            with self.assertRaises(ValueError):
                tap.export(archive, "0" * 64, "davis", out)

    def test_private_authentication_handle_without_reading(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "deployment-key"
            path.write_text("synthetic-test-credential")
            provider = {"key_file_env": "AVB_TEST_CREDENTIAL_HANDLE"}
            with patch.dict(os.environ, {"AVB_TEST_CREDENTIAL_HANDLE": str(path)}):
                path.chmod(0o644)
                with self.assertRaises(Invalid):
                    authentication_handle(provider)
                path.chmod(0o600)
                with (
                    patch.object(Path, "read_bytes", side_effect=AssertionError("must not read credential")),
                    patch.object(Path, "read_text", side_effect=AssertionError("must not read credential")),
                ):
                    self.assertEqual(authentication_handle(provider), ("file", str(path)))

    def test_trusted_expert_can_only_write_output_and_cannot_read_gt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, adapter, output = (root / n for n in ("input", "adapter", "output"))
            for p in (inputs, adapter, output):
                p.mkdir()
            (root / "private-gt.txt").write_text("hidden evaluator fixture")
            (inputs / "rgb.txt").write_text("public pixels")
            program = adapter / "expert.py"
            program.write_text(
                "import pathlib,sys,socket\n"
                "source,out,hidden=map(pathlib.Path,sys.argv[1:])\n"
                "assert source.read_text()=='public pixels'\n"
                "assert not hidden.exists()\n"
                "try:\n source.write_text('corrupt')\nexcept OSError:pass\nelse:raise RuntimeError('input writable')\n"
                "(out/'prediction.json').write_text('{}')\n"
            )
            result = offline_command(
                [sys.executable, str(program), str(inputs / "rgb.txt"), str(output), str(root / "private-gt.txt")],
                cwd=adapter,
                log=root / "log",
                timeout=10,
                devices="minimal",
                read_only=[Path(sys.prefix), adapter, inputs],
                writable=[output],
            )
            self.assertEqual(result["returncode"], 0, (root / "log").read_text())
            self.assertEqual((output / "prediction.json").read_text(), "{}")
            self.assertEqual((inputs / "rgb.txt").read_text(), "public pixels")


if __name__ == "__main__":
    unittest.main()
