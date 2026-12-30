"""Enforce the full native formal prediction barrier before reading any GT."""

from collections import Counter
from pathlib import Path

from .common import digest, file_hash, load_json
from .native_formal import require, sha, trial_key

TERMINAL = {"completed", "failed", "budget_exhausted", "uncertain_provider_result", "deadline_exceeded"}


def validate_global_release(admission, release):
    require(
        isinstance(release, dict) and release.get("schema") == "avb.native-formal-score-release.v1",
        "Global prediction release required",
    )
    require(
        release.get("candidate_sha256") == admission["candidate_sha256"],
        "Global release belongs to a different candidate",
    )
    for key, expected in {
        "all_predictions_sealed": True,
        "all_accounting_closed": True,
        "scoring_executed": False,
        "new_inference_permitted": False,
        "automatic_retries": False,
        "failures_retained": True,
    }.items():
        require(release.get(key) is expected, "Global release contract differs: " + key)
    reports = release.get("unit_reports", {})
    units = {u["name"]: u for u in admission["units"]}
    require(
        len(reports) == len(units) == 105
        and Counter(r.get("campaign_name") for r in reports.values()) == Counter(units.keys()),
        "All 105 admitted campaigns must close before any scoring",
    )
    campaigns, agent_jobs, expert_jobs = set(), set(), set()
    agents, experts = [], []
    for name, row in reports.items():
        unit = units[row["campaign_name"]]
        require(
            row.get("unit") == name and row.get("candidate_sha256") == admission["candidate_sha256"],
            "Unit report identity differs",
        )
        require(
            row.get("scoring_executed") is False
            and row.get("accounting_closed") is True
            and row.get("unresolved_requests") == 0,
            "Premature scoring or unresolved accounting",
        )
        require(
            sha(row.get("campaign")) and row["campaign"] not in campaigns and sha(row.get("prediction_seal_sha256")),
            "Missing or duplicated campaign seal",
        )
        campaigns.add(row["campaign"])
        require(
            Counter(trial_key(j) for j in row["agents"]) == Counter(trial_key(t) for t in unit["trials"]),
            "Original Agent membership differs",
        )
        require(
            Counter(j["sample_sha256"] for j in row["experts"]) == Counter(unit["samples"]),
            "All original same-input E1 predictions are required",
        )
        identities = {v["E1"] for v in unit["expert_plan"].values()}
        require(len(identities) == 1, "Unit must bind one frozen E1 identity")
        for job in row["agents"]:
            require(
                sha(job.get("job")) and job["job"] not in agent_jobs and job.get("state") in TERMINAL,
                "Agent prediction is duplicated or unfinished",
            )
            require(
                job.get("submission_verified") is (job["state"] == "completed"),
                "Fallback cannot count as successful completion",
            )
            require(
                sha(job.get("submission_seal_sha256"))
                if job["state"] == "completed"
                else job.get("submission_seal_sha256") is None,
                "Submission seal differs",
            )
            agent_jobs.add(job["job"])
            agents.append(job)
        for job in row["experts"]:
            require(
                sha(job.get("job")) and job["job"] not in expert_jobs and job.get("state") in {"completed", "failed"},
                "E1 is duplicated or unfinished",
            )
            require(
                job.get("arm") == "E1" and job.get("repeat") == 0 and job.get("expert_identity_sha256") in identities,
                "Expert identity differs",
            )
            require(
                sha(job.get("worker_receipt_sha256")) and sha(job.get("expert_seal_sha256")),
                "Expert receipt is missing",
            )
            expert_jobs.add(job["job"])
            experts.append(job)
    require(
        len(agents) == release.get("agent_trials") == 388
        and len(experts) == release.get("expert_tasks") == 303
        and release.get("inputs") == 303,
        "Global formal denominator changed",
    )
    require(
        release.get("agent_states") == dict(Counter(j["state"] for j in agents))
        and release.get("expert_states") == dict(Counter(j["state"] for j in experts)),
        "Global terminal counts differ",
    )
    return reports


def require_global_release(root, locked, seal, members, release_path):
    """Recheck local immutable bytes/ledger plus all remotely sealed reports."""
    from .campaign import formal_acceptance, open_campaign

    require(release_path is not None, "Native formal scoring requires the global 388/303 release")
    release_file = Path(release_path)
    require(
        release_file.is_absolute() and not release_file.is_symlink(), "Global release must be a host-owned regular file"
    )
    resolved_release = release_file.resolve()
    forbidden = [root, *(Path(directory).resolve() for _, directory in members)]
    require(
        all(resolved_release != p and p not in resolved_release.parents for p in forbidden),
        "Prediction directories cannot supply their own global score release",
    )
    admission = formal_acceptance(locked, root / "formal-acceptance.json")["native_release"]
    release = load_json(resolved_release)
    reports = validate_global_release(admission, release)
    row = next(r for r in reports.values() if r["campaign_name"] == locked["config"]["name"])
    require(
        row["campaign"] == locked["campaign"]
        and row["prediction_seal_sha256"] == file_hash(root / "prediction-seal.json"),
        "Local prediction seal changed after global release",
    )
    _, ledger, _ = open_campaign(root, load_samples=False, validate_runtime=False)
    require(not ledger.blocked() and ledger.summary()["unresolved_requests"] == 0, "Local accounting is unresolved")
    require(
        {j["id"]: j["state"] for j in ledger.store.jobs(ledger.campaign)}
        == {m["job"]: m["state"] for m in seal["members"]},
        "Local ledger and seal differ",
    )
    agents, experts = [], []
    for member, directory in members:
        definition = member["definition"]
        item = {k: definition[k] for k in ("sample_sha256", "arm", "repeat")}
        item.update(job=member["job"], state=member["state"])
        if Path(directory).resolve() == root:
            item.update(
                submission_verified=member["state"] == "completed",
                submission_seal_sha256=member["submission"]["seal_sha256"] if member["state"] == "completed" else None,
            )
            agents.append(item)
        else:
            item.update(
                expert_identity_sha256=definition["expert_identity_sha256"],
                worker_receipt_sha256=member["worker_receipt_sha256"],
                expert_seal_sha256=file_hash(Path(directory) / "expert-seal.json"),
            )
            experts.append(item)
    require(
        agents == row["agents"] and experts == row["experts"],
        "Local submission or expert evidence changed after global release",
    )
    return digest(release)
