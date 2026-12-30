"""Boundary validation for complete expert timelines, independent of scores."""

from pathlib import Path
import sys
import unittest


DEPLOY = Path(__file__).resolve().parents[2] / "src/code_vision/specialists"
sys.path.insert(0, str(DEPLOY))
from run_videoflow import windows


class VideoFlowSchedule(unittest.TestCase):
    def test_all_original_pairs_once_including_first_and_tail(self):
        for count in (4, 5, 20, 21, 33, 40, 50, 301):
            with self.subTest(frame_count=count):
                seen = []
                for images, targets in windows(count):
                    # MOF predicts the middle-to-next pairs. The author's final
                    # window uses only the final remainder of those predictions.
                    pairs = list(zip(images[1:-1], images[2:]))[-len(targets) :]
                    self.assertEqual(pairs, [(i, i + 1) for i in targets])
                    seen.extend(targets)
                self.assertEqual(seen, list(range(count - 1)))
                self.assertEqual(windows(count)[0][0][:2], [0, 0])

    def test_unsupported_short_input_or_changed_window_rejected(self):
        with self.assertRaises(ValueError):
            windows(3)
        with self.assertRaises(ValueError):
            windows(50, 7)


if __name__ == "__main__":
    unittest.main()
