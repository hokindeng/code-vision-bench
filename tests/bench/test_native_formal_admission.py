"""Admission contract tests; all receipts are synthetic in-memory fixtures."""

import copy, unittest
from code_vision.bench.common import Invalid, digest
from code_vision.bench.native_formal import CHECKS, validate_release
from native_formal_fixtures import make_candidate


class NativeAdmissionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = make_candidate()
        units = []
        for node in c["nodes"]:
            for unit in node["units"]:
                config = unit["candidate_config"]
                units.append(
                    {
                        "name": config["name"],
                        "samples": [s["sha256"] for s in unit["samples"]],
                        "trials": unit["trial_identities"],
                        **{k: config[k] for k in ["limits", "expert_plan", "evaluation_contract_sha256"]},
                    }
                )
        config = copy.deepcopy(c["nodes"][0]["units"][0]["candidate_config"])
        config["code_revision"] = "a" * 64
        cls.receipt = {
            "schema": "avb.native-formal-admission.v1",
            "accepted": True,
            "runtime_revision": config["code_revision"],
            "qualified_prediction_base_revision": c["prediction_semantics_base_sha256"],
            "model": c["model"],
            **{k: config[k] for k in ["harness", "codex_runtime", "generation", "deadline_epoch"]},
            "api_concurrency": 1,
            "all_predictions_before_any_score": True,
            "automatic_paid_retries": False,
            "original_coordinator_sha256": c["original_coordinator_sha256"],
            "candidate_sha256": digest(c),
            "score_barrier_source_sha256": "b" * 64,
            "expected_expert_tasks": 303,
            "qualification": {
                "original_inputs": 12,
                "completed_original_inputs": 12,
                "original_failure_count": 0,
                "protocols": [f"V{i:02}" for i in range(1, 10)],
                "real_one_pass_completed": True,
                "real_repeat_completed": True,
                "fallback_counted_as_success": False,
                "historical_failures_retained": True,
            },
            "evidence": {k: {"passed": True, "receipt_sha256": digest(["synthetic-fixture", k])} for k in CHECKS},
            "units": units,
            "api_cap_usd_micros": c["api_cap_usd_micros"],
        }
        cls.locked = {
            "config": config,
            "samples": [{"sha256": x} for x in units[0]["samples"]],
            "trials": units[0]["trials"],
        }
        config["native_formal_release_sha256"] = digest(cls.receipt)

    def reject_receipt(self, edit):
        locked = copy.deepcopy(self.locked)
        receipt = copy.deepcopy(self.receipt)
        edit(receipt)
        locked["config"]["native_formal_release_sha256"] = digest(receipt)
        with self.assertRaises(Invalid):
            validate_release(locked, receipt)

    def test_complete_bound_contract(self):
        self.assertEqual(validate_release(self.locked, self.receipt), self.receipt)

    def test_absent_release(self):
        with self.assertRaises(Invalid):
            validate_release(self.locked, None)

    def test_hash_tamper(self):
        receipt = copy.deepcopy(self.receipt)
        receipt["accepted"] = False
        with self.assertRaises(Invalid):
            validate_release(self.locked, receipt)

    def test_eleven_completed_blocks(self):
        self.reject_receipt(lambda r: r["qualification"].update(completed_original_inputs=11))

    def test_missing_protocol_blocks(self):
        self.reject_receipt(lambda r: r["qualification"]["protocols"].pop())

    def test_one_pass_not_real_blocks(self):
        self.reject_receipt(lambda r: r["qualification"].update(real_one_pass_completed=False))

    def test_fallback_blocks(self):
        self.reject_receipt(lambda r: r["qualification"].update(fallback_counted_as_success=True))

    def test_no_backup_blocks(self):
        self.reject_receipt(lambda r: r["evidence"].pop("second_device_and_resource_accounting"))

    def test_unknown_balance_blocks(self):
        self.reject_receipt(lambda r: r["evidence"]["shared_balance_and_finite_allocation"].update(passed=False))

    def test_different_runtime_blocks(self):
        self.reject_receipt(lambda r: r.update(runtime_revision="c" * 64))

    def test_different_cli_blocks(self):
        self.reject_receipt(lambda r: r["codex_runtime"].update(binary_sha256="c" * 64))

    def test_duplicate_unit_blocks(self):
        self.reject_receipt(lambda r: r["units"].__setitem__(1, r["units"][0]))

    def test_input_substitution_blocks(self):
        self.reject_receipt(lambda r: r["units"][0]["samples"].__setitem__(0, "c" * 64))

    def test_missing_repeat_blocks(self):
        def edit(r):
            unit = next(u for u in r["units"] if any(t["repeat"] == 1 for t in u["trials"]))
            unit["trials"] = [t for t in unit["trials"] if t["repeat"] != 1]

        self.reject_receipt(edit)

    def test_unbound_budget_blocks(self):
        self.reject_receipt(lambda r: r.update(api_cap_usd_micros=r["api_cap_usd_micros"] + 1))

    def test_changed_campaign_limit_blocks(self):
        locked = copy.deepcopy(self.locked)
        locked["config"]["limits"]["max_requests_per_episode"] += 1
        with self.assertRaises(Invalid):
            validate_release(locked, self.receipt)


if __name__ == "__main__":
    unittest.main()
