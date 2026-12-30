"""A moment-retrieval video keeps its complete timeline and its original labels."""

import unittest

from code_vision.bench.common import Invalid
from code_vision.bench.protocol_data import SampleConverter


class QVTimelineTests(unittest.TestCase):
    def converter(self, duration, annotation_duration, last_timestamp, **extra):
        row = {
            "qid": 1,
            "vid": "fixed-source",
            "duration": annotation_duration,
            "query": "Find the action.",
            "relevant_windows": [[1, 2]],
        }

        class Source:
            def text(self, name):
                return __import__("json").dumps(row)

        recipe = {
            "id": "qv-fixed",
            "task_id": "V09",
            "annotations": {
                "jsonl": "source.jsonl",
                "qid": 1,
                "video_id": "fixed-source",
                "duration_tolerance_s": 0.3,
                **extra,
            },
        }
        return SampleConverter(
            Source(), None, recipe, [{"timestamp_s": 0}, {"timestamp_s": last_timestamp}], [], duration, {}
        )

    def test_explicit_complete_timeline_keeps_last_frame_and_original_gt(self):
        for media, annotation, last in [(143.776967, 144, 143.7436), (130.28, 130, 130.24)]:
            with self.subTest(media=media):
                converter = self.converter(
                    media,
                    annotation,
                    last,
                    duration_policy="complete-media-and-annotation",
                    expected_media_duration_s=media,
                )
                inputs = converter.V09()
                self.assertEqual(inputs["duration_s"], max(media, annotation))
                self.assertGreater(inputs["duration_s"], last)
                self.assertEqual(converter.payload["relevant_windows"], [[1, 2]])
                self.assertEqual(converter.payload["timeline"]["official_annotation_duration_s"], annotation)
        legacy = self.converter(150.02, 150, 149.98)
        self.assertEqual(legacy.V09()["duration_s"], 150)
        self.assertNotIn("timeline", legacy.payload)

    def test_unreviewed_duration_and_truncated_timeline_are_rejected(self):
        for media, expected, last in [(130.28, 130.0, 130.24), (130.28, 130.28, 130.28), (131, 131, 130.9)]:
            with self.subTest(media=media, expected=expected, last=last):
                converter = self.converter(
                    media,
                    130,
                    last,
                    duration_policy="complete-media-and-annotation",
                    expected_media_duration_s=expected,
                )
                with self.assertRaises(Invalid):
                    converter.V09()


if __name__ == "__main__":
    unittest.main()
