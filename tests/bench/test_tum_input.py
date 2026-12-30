"""Official TUM annotation duplicates must not remove public video frames."""

import os
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from code_vision.bench.common import Invalid, file_hash, load_json
from code_vision.bench.protocol_data import prepare_dataset
from protocol_fixtures import raw_fixtures


class TumInputTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("AVB_REFERENCE_ROOT"), "Pinned official references are required")
    def test_duplicate_gt_matches_author_reader_and_keeps_complete_rgb(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, settings = raw_fixtures(root / "source", ["V07"])
            trajectory = root / "source/V07/groundtruth.txt"
            rows = trajectory.read_text().splitlines()
            # Unordered rows plus a later, different pose at the same stamp.
            trajectory.write_text("\n".join(reversed(rows)) + "\n1.101 9 8 7 0 0 0 1\n")
            original_hash = file_hash(trajectory)
            reference = Path(os.environ["AVB_REFERENCE_ROOT"]) / "trajectory/test/tum_benchmark_tools/associate.py"
            official = runpy.run_path(str(reference))["read_file_list"](str(trajectory))
            result = prepare_dataset(plan, root / "source", root / "prepared", settings)
            self.assertEqual(result["frames"], 5)
            sample = load_json(load_json(root / "prepared/samples.json")[0])
            self.assertEqual(len(sample["frames"]), 5)
            annotation = load_json(root / "prepared/private" / sample["id"] / "annotation.json")
            poses = np.load(root / "prepared/private" / annotation["poses"], allow_pickle=False)
            expected = [list(map(float, official[t][:3])) for t in sorted(official)]
            np.testing.assert_array_equal(poses[:, :3, 3], expected)
            self.assertEqual(annotation["trajectory_input_canonicalization"]["duplicate_rows"], 1)
            self.assertEqual(annotation["association"]["matched_frames"], 5)
            self.assertEqual(file_hash(trajectory), original_hash)
            receipt = load_json(root / "prepared/private" / (sample["id"] + ".receipt.json"))
            self.assertEqual(receipt["source_files"]["V07/groundtruth.txt"], original_hash)

    def test_duplicate_public_timestamps_and_invalid_final_pose_still_rejected(self):
        for case in ["public_timestamps", "final_quaternion"]:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                plan, settings = raw_fixtures(root / "source", ["V07"])
                if case == "public_timestamps":
                    path = root / "source/V07/rgb.txt"
                    path.write_text(path.read_text().replace("1.100 ", "1.000 "))
                else:
                    path = root / "source/V07/groundtruth.txt"
                    path.write_text(path.read_text() + "1.101 9 8 7 0 0 0 0\n")
                with self.assertRaises(Invalid):
                    prepare_dataset(plan, root / "source", root / "prepared", settings)
                self.assertFalse((root / "prepared/dataset-seal.json").exists())


if __name__ == "__main__":
    unittest.main()
