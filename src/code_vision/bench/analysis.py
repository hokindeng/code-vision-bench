"""Post-seal, scorer-owned inference for a preregistered complete formal suite.

This module has no Agent, provider, scheduler, or cloud dependency. It uses the
official sufficient statistics already produced by the independent scorer.
"""

from __future__ import annotations

import time

from .common import Invalid, finite, integer
from .statistics import holm, paired_cluster_interval, paired_cluster_randomization
from .tasks import TASKS


def validate_contract(contract):
    fields = {
        "schema",
        "protocol_inputs",
        "left_arm",
        "right_arm",
        "repeat",
        "cohorts",
        "primary_cohort",
        "bootstrap_seed",
        "randomization_seed",
        "draws",
        "alpha",
        "multiple_testing",
        "missing_p_value",
        "noninferiority_claims",
    }
    if (
        set(contract) != fields
        or contract["schema"] != "avb.statistics-contract.v1"
        or contract["left_arm"] != "native"
        or contract["right_arm"] != "E1"
        or contract["repeat"] != 0
        or type(contract["repeat"]) is not int
        or contract["cohorts"] != ["all", "official-audit", "sealed-confirmation"]
        or contract["primary_cohort"] != "all"
        or contract["multiple_testing"] != "holm"
        or contract["missing_p_value"] != 1
        or contract["noninferiority_claims"] is not False
    ):
        raise Invalid("An explicit primary native/E1 statistical contract is required")
    if (
        not isinstance(contract["protocol_inputs"], dict)
        or not contract["protocol_inputs"]
        or set(contract["protocol_inputs"]) - set(TASKS)
    ):
        raise Invalid("Freeze the complete protocol family and input counts")
    for task, count in contract["protocol_inputs"].items():
        integer(count, task + " primary inputs", 1)
    integer(contract["bootstrap_seed"], "bootstrap seed")
    integer(contract["randomization_seed"], "randomization seed")
    integer(contract["draws"], "statistical draws", 100, 100000)
    if finite(contract["alpha"], "alpha") != 0.05:
        raise Invalid("The preregistered family-wise alpha is 0.05")
    return contract


def protocol_summary(task, records, expected_samples, scorer, contract, *, deadline):
    """Retain failures, pair exact inputs, and recompute nonlinear aggregates."""
    validate_contract(contract)
    if task not in contract["protocol_inputs"] or len(expected_samples) != contract["protocol_inputs"][task]:
        raise Invalid("Primary analysis input count changed")
    if len(expected_samples) != len(set(expected_samples)):
        raise Invalid("Duplicate primary analysis input")
    selected = [r for r in records if r["task_id"] == task and r["repeat"] == 0 and r["arm"] in {"native", "E1"}]
    indexed = {}
    for row in selected:
        key = row["sample_sha256"], row["arm"]
        if (
            key in indexed
            or row["sample_sha256"] not in expected_samples
            or row["metric"] != TASKS[task].metric
            or row["split"] not in {"official-audit", "sealed-confirmation"}
            or type(row["fallback"]) is not bool
        ):
            raise Invalid("Primary analysis member, metric, cohort or failure flag changed")
        indexed[key] = row
    if set(indexed) != {(sha, arm) for sha in expected_samples for arm in ("native", "E1")}:
        raise Invalid("Primary analysis must retain every planned Agent/expert pair")
    pairs = []
    for sha in sorted(expected_samples):
        left, right = indexed[sha, "native"], indexed[sha, "E1"]
        if (left["source_family"], left["split"]) != (right["source_family"], right["split"]):
            raise Invalid("Paired source family or cohort differs")
        pairs.append(
            {"id": sha, "source_family": left["source_family"], "split": left["split"], "left": left, "right": right}
        )
    # Source labels are shared across arms and renderings, never counted as
    # independent frames, points, queries, or repeated Agent episodes.
    if any(
        len({p["split"] for p in pairs if p["source_family"] == family}) > 1
        for family in {p["source_family"] for p in pairs}
    ):
        raise Invalid("A statistical source family straddles exposure cohorts")
    direction = 1 if TASKS[task].higher_is_better else -1

    def aggregate(rows, weights):
        if time.time() >= deadline:
            raise TimeoutError("Finite statistical analysis window elapsed")
        return direction * scorer.aggregate(task, rows, weights)["value"]

    output = []
    for cohort in contract["cohorts"]:
        rows = [p for p in pairs if cohort == "all" or p["split"] == cohort]
        if not rows:
            output.append(
                {
                    "task_id": task,
                    "cohort": cohort,
                    "paired_inputs": 0,
                    "source_families": 0,
                    "inference_available": False,
                    "reason": "empty preregistered cohort",
                    "p_value": None,
                }
            )
            continue
        left = scorer.aggregate(task, [p["left"] for p in rows])["value"]
        right = scorer.aggregate(task, [p["right"] for p in rows])["value"]
        families = len({p["source_family"] for p in rows})
        result = {
            "task_id": task,
            "cohort": cohort,
            "metric": TASKS[task].metric,
            "higher_is_better": TASKS[task].higher_is_better,
            "left_arm": "native",
            "right_arm": "E1",
            "left_value": left,
            "right_value": right,
            "agent_advantage": direction * (left - right),
            "paired_inputs": len(rows),
            "source_families": families,
            "agent_fallbacks": sum(p["left"]["fallback"] for p in rows),
            "expert_fallbacks": sum(p["right"]["fallback"] for p in rows),
            "inference_available": families >= 2,
            "confirmation_evidence": cohort == "sealed-confirmation",
        }
        if families >= 2:
            bootstrap = paired_cluster_interval(
                rows, aggregate, seed=contract["bootstrap_seed"], draws=contract["draws"]
            )
            randomized = paired_cluster_randomization(
                rows, aggregate, seed=contract["randomization_seed"], draws=contract["draws"]
            )
            result.update(
                ci95_agent_advantage=bootstrap["ci95"],
                p_value=randomized["p_value"],
                bootstrap=bootstrap,
                randomization=randomized,
            )
        else:
            result.update(
                ci95_agent_advantage=None,
                p_value=None,
                reason="fewer than two independent source families; descriptive results only",
            )
        output.append(result)
    return output


def adjust_protocol_family(rows, contract):
    """Unavailable tests retain their preregistered place in each Holm family."""
    expected = set(contract["protocol_inputs"])
    for cohort in contract["cohorts"]:
        subset = [r for r in rows if r["cohort"] == cohort]
        if len(subset) != len(expected) or {r["task_id"] for r in subset} != expected:
            raise Invalid("Multiplicity family lost or duplicated a protocol")
        adjusted = holm({r["task_id"]: r["p_value"] if r["p_value"] is not None else 1 for r in subset})
        for row in subset:
            row["holm_p_value"] = adjusted[row["task_id"]] if row["p_value"] is not None else None
            row["holm_family_size"] = len(expected)
            row["primary_family"] = cohort == contract["primary_cohort"]
            row["supports_agent_superiority_in_this_cohort"] = bool(
                row["inference_available"]
                and not row.get("expert_fallbacks", 0)
                and row.get("agent_advantage", 0) > 0
                and row["ci95_agent_advantage"][0] > 0
                and row["holm_p_value"] <= contract["alpha"]
            )
    return rows
