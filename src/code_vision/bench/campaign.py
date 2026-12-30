"""Immutable campaign preparation, single-controller lock, sealing and backup."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import time

from .common import (
    Invalid,
    NeedsReview,
    atomic_write,
    digest,
    file_hash,
    integer,
    load_json,
    source_files,
    tree_manifest,
    write_json,
)
from .config import campaign_id, freeze_identity, validate
from .ledger import Ledger, TERMINAL
from .manifest import Sample


@contextmanager
def controller_lock(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (root / "controller.lock").open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise NeedsReview("A controller already owns this campaign") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def formal_acceptance(locked, path):
    receipt = load_json(path)
    if (
        digest(receipt) != locked["config"].get("formal_acceptance_sha256")
        or receipt.get("schema") != "avb.formal-acceptance.v1"
    ):
        raise Invalid("Formal acceptance receipt is missing or changed")
    if receipt.get("accepted") is not True or receipt.get("sample_sha256s") != sorted(
        s["sha256"] for s in locked["samples"]
    ):
        raise Invalid("Formal acceptance does not cover these exact samples")
    if receipt.get("expert_plan") != locked["config"].get("expert_plan") or receipt.get(
        "evaluation_contract_sha256"
    ) != locked["config"].get("evaluation_contract_sha256"):
        raise Invalid("Formal acceptance comparison/scorer binding differs")
    checks = {
        "real_service_identity_usage_and_cost",
        "complete_video_expert_and_scorer",
        "historical_source_exclusion",
        "causal_isolation",
        "background_recovery",
        "long_sample_throughput",
        "second_storage_copy",
        "failure_and_statistics_rules",
    }
    evidence = receipt.get("evidence", {})
    if set(evidence) != checks:
        raise Invalid("Formal acceptance requires all preregistered checks")
    import re

    for item in evidence.values():
        if (
            not isinstance(item, dict)
            or item.get("passed") is not True
            or not re.fullmatch(r"[0-9a-f]{64}", item.get("receipt_sha256", ""))
        ):
            raise Invalid("A formal acceptance check is unresolved")
    cohorts = {t["sample_sha256"]: t["split"] for t in locked["trials"]}
    if "official-audit" in cohorts.values():
        # The design permits a fixed official-subset audit of previously
        # exposed sources. It never becomes new confirmation evidence.
        audit = receipt.get("cohort_audit", {})
        if (
            audit.get("schema") != "avb.cohort-audit.v1"
            or audit.get("sample_cohorts") != cohorts
            or audit.get("confirmation_excludes_exposed_families") is not True
            or any(
                not re.fullmatch(r"[0-9a-f]{64}", audit.get(k, ""))
                for k in ("selection_receipt_sha256", "exposure_receipt_sha256")
            )
        ):
            raise Invalid("Official-audit work requires its exact selection and exposure audit")
    if locked["config"].get("native_codex_workspace") is True:
        from .native_formal import validate_release

        validate_release(locked, receipt.get("native_release"))
    return receipt


def prepare(root, config, sample_paths, trial_plan=None, *, acceptance_path=None):
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise Invalid("Preparation requires a new campaign directory; use resume for existing work")
    samples = [Sample(path) for path in sample_paths]
    if not samples:
        raise Invalid("No public samples supplied")
    indexed = {x.manifest["id"]: x for x in samples}
    if len(indexed) != len(samples) or len({x.sha256 for x in samples}) != len(samples):
        raise Invalid("Duplicate sample identity")
    if config.get("schema") != "avb.campaign.v1":
        raise Invalid("Design-review configurations cannot be executed")
    for sample in samples:
        if sample.manifest["synthetic"] != (config["mode"] in {"synthetic", "compatibility"}):
            raise Invalid("Synthetic and real inputs must be in separate campaigns")
        if (config["mode"] == "formal") != (sample.manifest["split"] in {"sealed-confirmation", "official-audit"}):
            if config["mode"] != "synthetic":
                raise Invalid("Development and confirmation samples cannot be mixed")
    # Reject cross-split source families before any trial is admitted.
    families = {}
    for sample in samples:
        family = sample.manifest["source_family"]
        families.setdefault(family, set()).add(sample.manifest["split"])
    if any(len(splits) > 1 for splits in families.values()):
        raise Invalid("A source family straddles development and confirmation")
    plan = (
        trial_plan
        if trial_plan is not None
        else [{"sample_id": s.manifest["id"], "arm": arm, "repeat": 0} for s in samples for arm in config["arms"]]
    )
    if not isinstance(plan, list) or not plan:
        raise Invalid("Explicit nonempty trial plan required")
    definitions = []
    for item in plan:
        if not isinstance(item, dict) or set(item) != {"sample_id", "arm", "repeat"}:
            raise Invalid("Invalid trial plan member")
        if item["sample_id"] not in indexed or item["arm"] not in config["arms"]:
            raise Invalid("Trial references an unknown sample or arm")
        integer(item["repeat"], "repeat index")
        s = indexed[item["sample_id"]]
        definitions.append(
            {
                **item,
                "sample_sha256": s.sha256,
                "task_id": s.manifest["task_id"],
                "source_family": s.manifest["source_family"],
                "split": s.manifest["split"],
            }
        )
    if len({digest(x) for x in definitions}) != len(definitions):
        raise Invalid("Duplicate trial plan entry")
    config = freeze_identity({**config, "planned_trials": len(definitions), "trial_plan_sha256": digest(definitions)})
    identity = campaign_id(config, [x.sha256 for x in samples])
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    locked = {
        "schema": "avb.locked.v1",
        "campaign": identity,
        "config": config,
        "samples": [{"id": s.manifest["id"], "path": str(s.path), "sha256": s.sha256} for s in samples],
        "trials": definitions,
    }
    if config["mode"] == "formal":
        if acceptance_path is None:
            raise Invalid("Prepare formal work only after its actual acceptance receipt exists")
        accepted = formal_acceptance(locked, acceptance_path)
        write_json(root / "formal-acceptance.json", accepted, immutable=True)
    write_json(root / "locked.json", locked, immutable=True)
    for name, path in source_files().items():
        atomic_write(root / "runtime-source" / name, path.read_bytes(), immutable=True)
    if digest({name: file_hash(root / "runtime-source" / name) for name in source_files()}) != config["code_revision"]:
        raise Invalid("Runtime source changed while preparing the campaign")
    ledger = Ledger(root, config, identity)
    for definition in definitions:
        ledger.enqueue(definition)
    write_json(
        root / "preparation.json",
        {
            "locked_sha256": file_hash(root / "locked.json"),
            "prepared_epoch": time.time(),
            "trials": len(definitions),
            "source_families": len(families),
        },
        immutable=True,
    )
    return locked


def open_campaign(root, *, verify_inputs=False, execution=False, validate_runtime=True, load_samples=True):
    root = Path(root).resolve()
    locked = load_json(root / "locked.json")
    if locked.get("schema") != "avb.locked.v1":
        raise Invalid("Invalid locked campaign")
    if file_hash(root / "locked.json") != load_json(root / "preparation.json")["locked_sha256"]:
        raise Invalid("Frozen campaign file changed")
    if validate_runtime or execution:
        validate(locked["config"], for_execution=execution)
    if (
        digest(locked["trials"]) != locked["config"]["trial_plan_sha256"]
        or len(locked["trials"]) != locked["config"]["planned_trials"]
    ):
        raise Invalid("Frozen trial plan changed")
    if campaign_id(locked["config"], [x["sha256"] for x in locked["samples"]]) != locked["campaign"]:
        raise Invalid("Frozen campaign identity changed")
    samples = {}
    for ref in locked["samples"] if load_samples else []:
        sample = Sample(ref["path"], verify_files=verify_inputs)
        if sample.sha256 != ref["sha256"] or sample.manifest["id"] != ref["id"]:
            raise Invalid("Frozen public input changed")
        samples[ref["id"]] = sample
    if execution and locked["config"]["mode"] == "formal":
        formal_acceptance(locked, root / "formal-acceptance.json")
    ledger = Ledger(root, locked["config"], locked["campaign"])
    expected = {digest({"campaign": locked["campaign"], "definition": x}) for x in locked["trials"]}
    rows = ledger.store.jobs(ledger.campaign)
    if {x["id"] for x in rows} != expected:
        raise Invalid("Persistent queue differs from the frozen denominator")
    return locked, ledger, samples


def plan(root):
    locked, ledger, samples = open_campaign(root, verify_inputs=False)
    from collections import Counter

    protocols = Counter(s.manifest["task_id"] for s in samples.values())
    arms = Counter(t["arm"] for t in locked["trials"])
    return {
        "campaign": locked["campaign"],
        "execution_enabled": locked["config"]["execution_enabled"],
        "protocol_inputs": dict(protocols),
        "trial_arms": dict(arms),
        "planned_trials": len(locked["trials"]),
        "source_families": len({s.manifest["source_family"] for s in samples.values()}),
        "full_input_frames": sum(len(s.manifest["frames"]) for s in samples.values()),
        "api_budget_usd_micros": locked["config"]["limits"]["campaign_usd_micros"],
        "provider_kind": locked["config"]["provider"]["kind"],
        "runtime_status": ledger.summary()["states"],
    }


def seal(root):
    root = Path(root).resolve()
    with controller_lock(root):
        locked, ledger, samples = open_campaign(root)
        summary = ledger.summary()
        rows = ledger.store.jobs(ledger.campaign)
        if summary["unresolved_requests"] or summary["needs_review"] or any(r["state"] not in TERMINAL for r in rows):
            raise NeedsReview("All planned trials and request accounting must be terminal before sealing")
        members = []
        for row in rows:
            definition = json.loads(row["definition"])
            member = {
                "job": row["id"],
                "definition": definition,
                "state": row["state"],
                "detail": row["detail"],
                "usage": ledger.job_usage(row["id"]),
                "code_execution": ledger.code_execution(row["id"]),
                "submission": None,
            }
            if row["state"] == "completed":
                path = root / "trials" / row["id"] / "submission-seal.json"
                submission = load_json(path)
                if submission["sample_sha256"] != samples[definition["sample_id"]].sha256 or submission[
                    "files"
                ] != tree_manifest(path.parent / "submission"):
                    raise Invalid("Completed submission changed")
                member["submission"] = {"seal_sha256": file_hash(path), "files": submission["files"]}
            members.append(member)
        artifact = {
            "schema": "avb.prediction-seal.v1",
            "campaign": locked["campaign"],
            "locked_sha256": file_hash(root / "locked.json"),
            "mode": locked["config"]["mode"],
            "planned_trials": len(rows),
            "members": members,
            "summary": summary,
            "quality_evaluated": False,
        }
        write_json(root / "prediction-seal.json", artifact, immutable=True)
        return artifact


def backup(root, destination):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    if root == destination or root in destination.parents or destination.exists():
        raise Invalid("Backup destination must be new and outside the campaign")
    import shutil

    with controller_lock(root):
        _, ledger, _ = open_campaign(root)
        destination.mkdir(parents=True, mode=0o700)
        ledger.backup(destination / "state.sqlite3")
        for path in root.iterdir():
            if path.name.startswith("state.sqlite3") or path.name == "controller.lock":
                continue
            if path.is_symlink():
                raise Invalid("Symlink in campaign")
            if path.is_dir():
                # A private full artifact copy; input manifests still reference
                # separately retained immutable public data, recorded below.
                tree_manifest(path)
                shutil.copytree(path, destination / path.name)
            else:
                shutil.copy2(path, destination / path.name)
        manifest = tree_manifest(destination)
        write_json(
            destination / "backup-manifest.json",
            {"files": manifest, "external_inputs": load_json(root / "locked.json")["samples"]},
            immutable=True,
        )
        return {"files": len(manifest), "manifest_sha256": file_hash(destination / "backup-manifest.json")}
