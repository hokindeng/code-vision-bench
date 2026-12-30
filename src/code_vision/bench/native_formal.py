"""Additional admission for an evidence-bound native formal release.

The existing data/expert/scorer/cohort acceptance remains mandatory. The
receipt was issued once, for the 388 sessions of the paper, after the referenced
evidence had been verified. No command in this repository creates one.
"""

from collections import Counter
import re
from .common import Invalid, digest

CHECKS = {
    "original_twelve_real_complete_and_scored",
    "all_nine_native_routes",
    "real_one_pass_and_repeat",
    "input_expert_scorer_statistics_bindings",
    "global_agent_and_expert_score_barrier",
    "shared_balance_and_finite_allocation",
    "deadline_and_throughput",
    "second_device_and_resource_accounting",
}


def require(condition, message):
    if not condition:
        raise Invalid(message)


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def trial_key(row):
    return row["sample_sha256"], row["arm"], row["repeat"]


def validate_release(locked, receipt):
    c = locked["config"]
    require(
        isinstance(receipt, dict) and digest(receipt) == c.get("native_formal_release_sha256"),
        "Native formal release is absent or changed",
    )
    require(
        receipt.get("schema") == "avb.native-formal-admission.v1" and receipt.get("accepted") is True,
        "Native formal admission is not accepted",
    )
    require(
        receipt.get("runtime_revision") == c["code_revision"]
        and sha(receipt.get("qualified_prediction_base_revision")),
        "Native runtime qualification binding differs",
    )
    require(receipt.get("model") == c["provider"]["model"] == "us.openai.gpt-6.3-astra", "Native formal model differs")
    require(
        receipt.get("harness") == c["harness"]
        and receipt.get("codex_runtime") == c["codex_runtime"]
        and receipt.get("generation") == c["generation"],
        "Qualified native execution settings differ",
    )
    require(
        receipt.get("deadline_epoch") == c["deadline_epoch"]
        and receipt.get("api_concurrency") == c["limits"]["api_concurrency"] == 1,
        "Native formal deadline or API concurrency differs",
    )
    require(
        receipt.get("all_predictions_before_any_score") is True and receipt.get("automatic_paid_retries") is False,
        "Native formal scoring/retry contract differs",
    )
    require(
        sha(receipt.get("original_coordinator_sha256"))
        and sha(receipt.get("candidate_sha256"))
        and sha(receipt.get("score_barrier_source_sha256")),
        "Original scope or scoring entrypoint binding missing",
    )
    q = receipt.get("qualification", {})
    require(
        q.get("original_inputs") == q.get("completed_original_inputs") == 12 and q.get("original_failure_count") == 0,
        "All original twelve native tasks must really complete",
    )
    require(
        q.get("protocols") == [f"V{i:02}" for i in range(1, 10)]
        and q.get("real_one_pass_completed") is True
        and q.get("real_repeat_completed") is True,
        "Nine real native routes and experimental arms are required",
    )
    require(
        q.get("fallback_counted_as_success") is False and q.get("historical_failures_retained") is True,
        "Failure/completion denominator contract differs",
    )
    evidence = receipt.get("evidence", {})
    require(set(evidence) == CHECKS, "All native formal acceptance checks are required")
    for row in evidence.values():
        require(
            isinstance(row, dict) and row.get("passed") is True and sha(row.get("receipt_sha256")),
            "Native formal evidence is unresolved",
        )
    units = receipt.get("units", [])
    require(
        isinstance(units, list) and len(units) == 105 and len({u["name"] for u in units}) == 105,
        "Original native formal units differ",
    )
    samples = [s for u in units for s in u["samples"]]
    trials = [t for u in units for t in u["trials"]]
    require(
        len(samples) == len(set(samples)) == 303 and all(sha(s) for s in samples),
        "Original native formal input denominator differs",
    )
    require(
        len(trials) == len({trial_key(t) for t in trials}) == 388
        and {t["sample_sha256"] for t in trials} == set(samples),
        "Original native formal trial denominator differs",
    )
    require(
        Counter((t["arm"], t["repeat"]) for t in trials)
        == {("native", 0): 303, ("one_pass", 0): 50, ("native", 1): 35},
        "Native formal arm/repeat membership differs",
    )
    require(
        receipt.get("expected_expert_tasks") == 303
        and all(set(t["sample_sha256"] for t in u["trials"]) == set(u["samples"]) for u in units),
        "Same-input expert or unit membership differs",
    )
    unit = next((u for u in units if u["name"] == c["name"]), None)
    require(
        unit is not None and sorted(unit["samples"]) == sorted(s["sha256"] for s in locked["samples"]),
        "Campaign is outside the accepted native formal scope",
    )
    require(
        Counter(trial_key(t) for t in unit["trials"]) == Counter(trial_key(t) for t in locked["trials"]),
        "Campaign trial membership differs from native admission",
    )
    for field in ["limits", "expert_plan", "evaluation_contract_sha256"]:
        require(unit.get(field) == c.get(field), "Accepted native formal field differs: " + field)
    require(
        receipt.get("api_cap_usd_micros") == sum(u["limits"]["campaign_usd_micros"] for u in units),
        "Global native formal allocation differs",
    )
    return receipt
