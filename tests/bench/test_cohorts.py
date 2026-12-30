"""Exposure labels cannot turn a historical audit into fresh confirmation."""

import copy
from pathlib import Path
import tempfile
import unittest

from code_vision.bench.campaign import formal_acceptance
from code_vision.bench.common import Invalid, digest, load_json, write_json
from code_vision.bench.fixtures import make_samples
from code_vision.bench.manifest import Sample


CHECKS = {
    "real_service_identity_usage_and_cost",
    "complete_video_expert_and_scorer",
    "historical_source_exclusion",
    "causal_isolation",
    "background_recovery",
    "long_sample_throughput",
    "second_storage_copy",
    "failure_and_statistics_rules",
}


class CohortTests(unittest.TestCase):
    def formal_campaign(self, root):
        acceptance = {
            "schema": "avb.formal-acceptance.v1",
            "accepted": True,
            "sample_sha256s": ["sample"],
            "expert_plan": {"V04": "fixture-expert"},
            "evaluation_contract_sha256": "b" * 64,
            "evidence": {name: {"passed": True, "receipt_sha256": digest(name)} for name in CHECKS},
        }
        write_json(root / "formal-acceptance.json", acceptance)
        return {
            "campaign": "formal-fixture",
            "config": {
                "mode": "formal",
                "expert_plan": acceptance["expert_plan"],
                "evaluation_contract_sha256": "b" * 64,
                "formal_acceptance_sha256": digest(acceptance),
            },
            "trials": [
                {
                    "sample_sha256": "sample",
                    "arm": "native",
                    "repeat": 0,
                    "source_family": "unexposed",
                    "split": "official-audit",
                    "task_id": "V04",
                }
            ],
            "samples": [{"id": "sample", "sha256": "sample"}],
        }

    def test_audit_requires_exact_frozen_membership_and_exposure_evidence(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            locked = self.formal_campaign(root / "campaign")
            path = root / "campaign/formal-acceptance.json"
            receipt = load_json(path)
            with self.assertRaisesRegex(Invalid, "exact selection and exposure"):
                formal_acceptance(locked, path)
            receipt["cohort_audit"] = {
                "schema": "avb.cohort-audit.v1",
                "sample_cohorts": {"sample": "official-audit"},
                "selection_receipt_sha256": digest("synthetic selection receipt"),
                "exposure_receipt_sha256": digest("synthetic exposure receipt"),
                "confirmation_excludes_exposed_families": True,
            }

            def check(value):
                write_json(path, value)
                locked["config"]["formal_acceptance_sha256"] = digest(value)
                return formal_acceptance(locked, path)

            self.assertEqual(check(receipt), receipt)
            for change in (
                {"sample_cohorts": {"sample": "sealed-confirmation"}},
                {"sample_cohorts": {}},
                {"confirmation_excludes_exposed_families": False},
                {"exposure_receipt_sha256": ""},
            ):
                bad = copy.deepcopy(receipt)
                bad["cohort_audit"].update(change)
                with self.subTest(change=change), self.assertRaises(Invalid):
                    check(bad)

    def test_exposure_metadata_stays_outside_agent_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = Path(make_samples(root / "data", ["V08"])[0])
            sample = load_json(path)
            sample["split"] = "official-audit"
            sample["provenance"]["exposure"] = "PRIVATE-EXPOSURE-RECEIPT"
            write_json(path, sample)
            view = Sample(path).public_view()
            self.assertNotIn("split", view)
            self.assertNotIn("provenance", view)
            self.assertNotIn("PRIVATE-EXPOSURE-RECEIPT", str(view))
