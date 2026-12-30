"""Offline regression and negative checks. The point and moment examples are synthetic."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "results" / "analysis"))

import profiles
import comparison
import metrics
import reproduce


class Metrics(unittest.TestCase):
    def test_first_query_and_strict_distance(self):
        rows = [(0, 0, 0, 0, True, 0, 0, True), (1, 0, 0, 0, True, 2, 0, True)]
        scores, aj = metrics.point_jaccard(rows, 512, 256)
        self.assertEqual(scores[1], 0)
        self.assertEqual(scores[2], 1)
        self.assertAlmostEqual(aj, 0.8)

    def test_visibility_changes_the_union(self):
        rows = [(1, 0, 4, 5, True, 4, 5, True), (2, 0, 0, 0, False, 7, 0, True), (3, 0, 8, 8, True, 0, 0, False)]
        _, aj = metrics.point_jaccard(rows, 256, 256)
        self.assertAlmostEqual(aj, 1 / 3)
        with self.assertRaises(ValueError):
            metrics.point_jaccard([], 256, 256)

    def test_count_zero_and_rounding(self):
        self.assertEqual(metrics.normalized_count_error(6, 0), 60)
        self.assertEqual(metrics.normalized_count_error(2.5, 2), 0)
        with self.assertRaises(ValueError):
            metrics.normalized_count_error(-1, 3)

    def test_intervals_one_to_one(self):
        refs = [(2, 3), (6, 8)]
        ranked = [(2, 3, 0.98), (2, 3, 0.9), (6, 8, 0.1)]
        self.assertAlmostEqual(metrics.moment_ap(ranked, refs)[1], (1 + 2 / 3) / 2)
        self.assertEqual(metrics.moment_ap([], refs)[1], 0.0)
        self.assertEqual(metrics.moment_ap([(0, 1, 0.7)] * 10 + [(2, 3, 0.1)], refs)[1], 0.0)

    def test_adjustment_and_missing_tests(self):
        adjusted = metrics.holm({"a": 0.001, "b": 0.004, "c": 0.004, "d": None})
        self.assertAlmostEqual(adjusted["a"], 0.009)
        self.assertAlmostEqual(adjusted["b"], 0.032)
        self.assertEqual(adjusted["b"], adjusted["c"])
        self.assertIsNone(adjusted["d"])
        with self.assertRaises(ValueError):
            metrics.holm({"a": -1})

    def test_direction_and_gate(self):
        self.assertEqual(metrics.signed_gap(3, 5, "down"), 2)
        self.assertTrue(metrics.supported(0.085, 0.0177, 0.0432, 0))
        self.assertFalse(metrics.supported(0.1444, 0.0614, 0.0081, 11))
        self.assertFalse(metrics.supported(0.05, 0.0, 0.01, 0))
        self.assertFalse(metrics.supported(0.02, None, None, 0))

    def test_full_denominator_and_mix(self):
        a, b = metrics.contributions(4.25, 7.66, 75, 72)
        self.assertAlmostEqual(a + b, 4.25)
        self.assertLess(b, 0)
        self.assertAlmostEqual(metrics.mix(0, 1, -3), -3)
        with self.assertRaises(ValueError):
            metrics.mix(1.5, 1, -3)

    def test_profile_definition(self):
        self.assertEqual(profiles.credit(14, 5, 5), 0.6875)
        self.assertEqual(profiles.credit(5, 5, 14), 0.3125)
        self.assertEqual(profiles.credit(0, 10, 0), 0.5)
        self.assertEqual(profiles.credit(7, 0, 0), 1)
        for values in [(0, 0, 0), (1, 1, -1), (1.0, 0, 1), (True, 1, 0)]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                profiles.credit(*values)

    def test_all_axes_and_repair(self):
        primary = profiles.verify()
        self.assertEqual([r["task"] for r in primary], list(profiles.TASKS))
        self.assertEqual(sum(int(r["n"]) for r in primary), 303)
        self.assertEqual(profiles.counts(primary[4]), (2, 0, 10))
        self.assertEqual(profiles.counts(primary[8]), (61, 14, 23))
        (revision,) = [r for r in profiles.read("profiles") if r["comparator"] == "Revised specialist"]
        self.assertEqual(profiles.counts(revision), (55, 16, 27))
        self.assertAlmostEqual(sum(profiles.shares(primary[2])), 1.0)

    def test_bad_profiles(self):
        for field, bad in (
            ("direction", "down"),
            ("n", "31"),
            ("agent_share", "0.75"),
            ("agent_failed", "1"),
            ("gap_q1", "inf"),
            ("other_score", "0"),
            ("ties", "5"),
            ("groups", "29"),
            ("gap_median", "-0.99"),
        ):
            rows = profiles.read("profiles")
            rows[0][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                profiles.verify(rows)
        with self.assertRaises(ValueError):
            profiles.verify(profiles.read("profiles")[:-1])

    def test_plot_and_intersection(self):
        from xml.etree import ElementTree

        axes = profiles.verify()
        svg = profiles.render(axes)
        self.assertEqual(svg, (reproduce.FIGURES / "radar.svg").read_text(encoding="utf-8"))
        doc = ElementTree.fromstring(svg)
        self.assertEqual(len(doc.findall(".//{*}polygon")), 6)
        self.assertEqual(len(doc.findall(".//{*}circle")), 10)
        self.assertEqual(len(doc.findall(".//{*}rect")), 11)
        with self.assertRaises(ValueError):
            profiles.render(axes[::-1])
        bounds = profiles.span_bounds()
        self.assertEqual(bounds[-1], ("Moment retrieval", 10, 6, 8, 4, 6))
        self.assertEqual(bounds[1][-2:], (0, 1))
        self.assertEqual(bounds[3][-2:], (0, 0))

    def test_tolerance_figure(self):
        """No script draws tracking.svg, so compare its curves with the table."""
        import re

        svg = (reproduce.FIGURES / "tracking.svg").read_text(encoding="utf-8")
        drawn = [
            [float(pair.split(",")[1]) for pair in points.split()]
            for points in re.findall(r'<polyline[^>]* points="([^"]+)"', svg)
        ]
        values = reproduce.dots()
        expected = [
            reproduce.curve(values, source, population)
            for source in ("RGB-Stacking", "DAVIS")
            for population in ("Both", "All")
        ]
        self.assertEqual(len(drawn), 4)
        for line, gaps in zip(drawn, expected):
            for y, gap in zip(line, gaps, strict=True):
                self.assertAlmostEqual((300 - y) / 8.1, gap, delta=0.001)

    def test_observed_summary(self):
        reproduce.verify_files()
        self.assertEqual(reproduce.report(), (reproduce.RESULTS / "RESULTS.md").read_text(encoding="utf-8"))
        self.assertIn("yields +2.81 AJ points", reproduce.report(0.5))
        self.assertIn("yields -2.89 AJ points", reproduce.report(0))


class CompletePanels(unittest.TestCase):
    def test_follow_up(self):
        rows = comparison.comparison()
        self.assertEqual(sum(r["inputs"] for r in rows), 303)
        self.assertEqual(rows[3]["agent_leads"], 56)
        self.assertAlmostEqual(rows[8]["holm"], 0.2105789421)
        self.assertIsNone(rows[5]["holm"])

    def test_crossed_margins(self):
        sample = comparison.read("transitions")[-1]
        comparison.transitions(sample)
        sample.update(WT="2", WL="4")
        with self.assertRaisesRegex(ValueError, "Completed margin"):
            comparison.transitions(sample)

    def test_family_recalculation(self):
        panel = comparison.read("completed")
        panel[8]["holm"] = "0.28077192280771923"
        with self.assertRaisesRegex(ValueError, "Holm"):
            comparison.scores(panel)

    def test_timing(self):
        rows, cases = comparison.programs()
        self.assertEqual(rows[-1]["image_then_positive"], 205)
        self.assertEqual(rows[-3]["later_matched"], 0)
        self.assertEqual(sum(c["blocks"] - c["returns"] for c in cases), 12)

    def test_unmatched_return(self):
        example = comparison.read("examples")[0]
        rows = [r for r in comparison.read("episodes") if r["task"] == example["task"]]
        rows[-1]["image_item"] = "0"
        with self.assertRaisesRegex(ValueError, "Unobserved"):
            comparison.episode(rows, example)

    def test_reverse_causation(self):
        example = comparison.read("examples")[0]
        rows = [r for r in comparison.read("episodes") if r["task"] == example["task"]]
        rows[0]["observed_return_request"] = "1"
        with self.assertRaisesRegex(ValueError, "ordering"):
            comparison.episode(rows, example)


if __name__ == "__main__":
    unittest.main()
