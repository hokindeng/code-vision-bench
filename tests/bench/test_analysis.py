"""Complete paired denominators and scorer-owned statistical conclusions."""

import copy
import subprocess
import sys
import time
import unittest

import numpy as np

from code_vision.bench.analysis import adjust_protocol_family, protocol_summary, validate_contract
from code_vision.bench.common import Invalid


def contract(tasks=None):
    return {
        "schema": "avb.statistics-contract.v1",
        "protocol_inputs": tasks or {"V08": 3},
        "left_arm": "native",
        "right_arm": "E1",
        "repeat": 0,
        "cohorts": ["all", "official-audit", "sealed-confirmation"],
        "primary_cohort": "all",
        "bootstrap_seed": 42,
        "randomization_seed": 43,
        "draws": 100,
        "alpha": 0.05,
        "multiple_testing": "holm",
        "missing_p_value": 1,
        "noninferiority_claims": False,
    }


class Aggregate:
    def __init__(self):
        self.weights = []

    def aggregate(self, task, records, weights=None):
        if weights is None:
            weights = [1] * len(records)
        self.weights.append(weights)
        return {"value": float(np.average([r["value"] for r in records], weights=weights))}


def records():
    return [
        {
            "job": str(i) + arm,
            "task_id": "V08",
            "sample_sha256": str(i),
            "arm": arm,
            "repeat": 0,
            "metric": "normalized_MAE",
            "split": "sealed-confirmation",
            "source_family": "family-" + str(i),
            "fallback": False,
            "value": 0.2 if arm == "native" else 0.5,
        }
        for i in range(3)
        for arm in ["native", "E1"]
    ]


class AnalysisTests(unittest.TestCase):
    def summary(self, rows=None, cfg=None, scorer=None):
        return protocol_summary(
            "V08",
            records() if rows is None else rows,
            ["0", "1", "2"],
            scorer or Aggregate(),
            cfg or contract(),
            deadline=time.time() + 60,
        )

    def test_statistics_load_without_the_agent_runtime(self):
        code = """import importlib.abc, sys
class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] == 'inspect_ai' or name.startswith(('code_vision.sandbox', 'code_vision.bench.runner')):
            raise ImportError('The statistics imported the agent runtime: ' + name)
sys.meta_path.insert(0, NoRuntime())
import code_vision.bench.analysis
"""
        checked = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(checked.returncode, 0, checked.stderr[-2000:])

    def test_lower_metrics_have_positive_advantage_and_failed_rows_remain(self):
        rows = records()
        rows[0].update(fallback=True, value=0.9)
        result = self.summary(rows)
        self.assertEqual(result[0]["paired_inputs"], 3)
        self.assertEqual(result[0]["agent_fallbacks"], 1)
        self.assertAlmostEqual(result[0]["agent_advantage"], 0.5 - (0.9 + 0.2 + 0.2) / 3)
        self.assertEqual(result[1]["paired_inputs"], 0)
        self.assertTrue(result[2]["confirmation_evidence"])

    def test_incomplete_duplicate_and_mispaired_members_are_rejected(self):
        for kind in ["missing", "duplicate", "family", "cohort"]:
            rows = records()
            if kind == "missing":
                rows.pop()
            if kind == "duplicate":
                rows.append(copy.deepcopy(rows[0]))
            if kind == "family":
                rows[0]["source_family"] = "changed"
            if kind == "cohort":
                rows[0]["split"] = "official-audit"
            with self.subTest(kind=kind), self.assertRaises(Invalid):
                self.summary(rows)

    def test_single_source_is_descriptive_and_repeats_do_not_add_pairs(self):
        rows = records()
        for row in rows:
            row["source_family"] = "one-laboratory"
        rows.extend([{**row, "repeat": 1, "value": 999} for row in list(rows)])
        result = self.summary(rows)[0]
        self.assertEqual(result["paired_inputs"], 3)
        self.assertFalse(result["inference_available"])
        self.assertIsNone(result["ci95_agent_advantage"])
        self.assertIsNone(result["p_value"])

    def test_scorer_receives_cluster_multiplicities(self):
        rows = records()
        for row in rows:
            if row["sample_sha256"] in ["0", "1"]:
                row["source_family"] = "same-video-clean-final"
        scorer = Aggregate()
        self.summary(rows, scorer=scorer)
        self.assertTrue(any(w != [1, 1, 1] for w in scorer.weights))
        self.assertTrue(all(w[0] == w[1] for w in scorer.weights))

    def test_holm_keeps_unavailable_protocol_and_expert_failure_blocks_claim(self):
        cfg = contract({"V08": 3, "V06": 7})
        rows = self.summary()
        for row in rows:
            if row["inference_available"]:
                row.update(p_value=0.01, ci95_agent_advantage=[0.1, 0.4], agent_advantage=0.3, expert_fallbacks=1)
        rows.extend(
            [
                {"task_id": "V06", "cohort": c, "paired_inputs": 7, "inference_available": False, "p_value": None}
                for c in cfg["cohorts"]
            ]
        )
        result = adjust_protocol_family(rows, cfg)
        self.assertAlmostEqual(result[0]["holm_p_value"], 0.02)
        self.assertFalse(result[0]["supports_agent_superiority_in_this_cohort"])
        self.assertIsNone(result[-1]["holm_p_value"])
        with self.assertRaises(Invalid):
            adjust_protocol_family(result[:-1], cfg)

    def test_statistical_scope_cannot_change_to_selected_best_repeats(self):
        for change in [{"repeat": 1}, {"noninferiority_claims": True}, {"left_arm": "best_of_models"}]:
            with self.subTest(change=change), self.assertRaises(Invalid):
                validate_contract({**contract(), **change})


if __name__ == "__main__":
    unittest.main()
