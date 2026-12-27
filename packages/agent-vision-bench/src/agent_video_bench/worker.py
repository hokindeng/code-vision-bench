"""Immutable expert-worker handoff without shared SQLite or cloud lifecycle calls.

This local spool is a transport boundary: deployment may copy it over the
approved private connection. A lost official job is never automatically rerun
on another device. Protocol-specific model adapters remain separately accepted.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from .campaign import controller_lock, open_campaign
from .common import Invalid, LimitReached, NeedsReview, digest, file_hash, inside, load_json, tree_manifest, write_json
from .evaluation import fixed_fallback
from .manifest import Sample
from .process import offline_command
from .tasks import TASKS, validate_prediction


def validate_spec(spec, *, execution=False):
    if spec.get("schema") != "avb.expert-worker.v1" or spec.get("kind") not in {"fixture", "official_command"}:
        raise Invalid("Explicit expert worker spec required")
    if type(spec.get("execution_enabled")) is not bool or (execution and not spec["execution_enabled"]):
        raise Invalid("Worker execution is disabled")
    identity = spec.get("identity", {})
    if set(identity) != {"model_id", "source_commit", "environment_sha256", "weights_sha256", "protocol_acceptance_sha256"}:
        raise Invalid("Complete expert source, weights, environment and protocol identity required")
    if not all(isinstance(x, str) and x for x in identity.values()):
        raise Invalid("Unresolved expert identity")
    from .common import integer
    integer(spec.get("max_jobs"), "worker job limit", 1)
    integer(spec.get("job_timeout_seconds"), "worker wall limit", 1)
    if spec["kind"] == "official_command" and execution:
        authorization = spec.get("authorization", {})
        if not authorization.get("reference") or not authorization.get("approved_by"):
            raise Invalid("A separately approved worker batch is required")
        if type(spec.get("deadline_epoch")) not in (int, float) or not time.time() < spec["deadline_epoch"] < float("inf"):
            raise LimitReached("Worker experiment window has elapsed")
        integer(authorization.get("gpu_window_seconds"), "authorized GPU experiment window", 1)
        if spec.get("network_allowed") is not False or spec.get("training_enabled") is not False:
            raise Invalid("Expert inference must be offline and use existing weights")
    return spec


def export_bundle(root, spec_path, destination):
    locked, _, samples = open_campaign(root, verify_inputs=True)
    spec = validate_spec(load_json(spec_path))
    if spec["kind"] == "fixture" and locked["config"]["mode"] != "synthetic":
        raise Invalid("Fixture experts cannot be substituted for real benchmark experts")
    supported = set(spec.get("task_ids", TASKS))
    if not supported or supported - set(TASKS):
        raise Invalid("Invalid expert task allowlist")
    samples = {k: v for k, v in samples.items() if v.manifest["task_id"] in supported}
    if not samples:
        raise Invalid("No campaign samples match this expert's task allowlist")
    arm = spec.get("arm", "E1")
    if arm not in {"E1", "E2"}:
        raise Invalid("Expert role must be E1 or E2")
    if spec["kind"] == "official_command":
        bindings = locked["config"].get("expert_plan", {})
        for sample in samples.values():
            if bindings.get(sample.manifest["task_id"], {}).get(arm) != digest(spec["identity"]):
                raise Invalid("This expert was not frozen in the campaign comparison plan")
    if spec["max_jobs"] < len(samples):
        raise Invalid("Worker job allowance cannot cover the frozen sample set")
    destination = Path(destination).resolve()
    if destination.exists():
        raise Invalid("Expert bundle destination must be new")
    destination.mkdir(parents=True, mode=0o700)
    write_json(destination / "worker-spec.json", spec, immutable=True)
    requests = []
    for sample in samples.values():
        data = destination / "inputs" / sample.sha256
        data.mkdir(parents=True, mode=0o700)
        # Only public RGB and the allowlisted manifest; never the source directory.
        for frame in sample.manifest["frames"]:
            target = data / frame["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(inside(sample.root, frame["path"]), target)
        write_json(data / "sample.json", sample.manifest, immutable=True)
        request = {"schema": "avb.expert-request.v1", "campaign": locked["campaign"],
                   "sample_sha256": sample.sha256, "sample_path": f"inputs/{sample.sha256}/sample.json",
                   "task_id": sample.manifest["task_id"], "temporal_access": TASKS[sample.manifest["task_id"]].temporal_access,
                   "worker_spec_sha256": digest(spec), "expert_identity_sha256": digest(spec["identity"]),
                   "synthetic": sample.manifest["synthetic"], "arm": arm}
        identity = digest(request)
        write_json(destination / "requests" / (identity + ".json"), request, immutable=True)
        requests.append(identity)
    bundle = {"schema": "avb.expert-bundle.v1", "campaign": locked["campaign"], "worker_spec_sha256": digest(spec),
              "requests": requests, "files": tree_manifest(destination)}
    write_json(destination / "bundle.json", bundle, immutable=True)
    return {"jobs": len(requests), "bundle_sha256": file_hash(destination / "bundle.json")}


def worker_once(bundle_path, root, request_id):
    bundle_path, root = Path(bundle_path).resolve(), Path(root).resolve()
    from .common import identifier
    identifier(request_id, "worker request id")
    bundle = load_json(bundle_path / "bundle.json")
    if request_id not in bundle["requests"]:
        raise Invalid("Worker request was not in its frozen handoff")
    spec = validate_spec(load_json(bundle_path / "worker-spec.json"), execution=True)
    if digest(spec) != bundle["worker_spec_sha256"]:
        raise Invalid("Worker spec changed after handoff")
    from .allocation import require_expert_enrolled
    require_expert_enrolled(bundle_path, spec)
    request = load_json(bundle_path / "requests" / (request_id + ".json"))
    if digest(request) != request_id or request["worker_spec_sha256"] != digest(spec):
        raise Invalid("Expert request identity changed")
    sample_path = inside(bundle_path, request["sample_path"])
    sample = Sample(sample_path)
    if sample.sha256 != request["sample_sha256"]:
        raise Invalid("Expert input identity changed")
    if spec["kind"] == "fixture" and sample.manifest["synthetic"] is not True:
        raise Invalid("Fixture worker requires synthetic inputs")
    with controller_lock(root):
        state_path = root / "worker-state.json"
        state = load_json(state_path) if state_path.exists() else {"bundle_sha256": file_hash(bundle_path / "bundle.json"), "jobs": {}}
        if state["bundle_sha256"] != file_hash(bundle_path / "bundle.json"):
            raise Invalid("Worker state is bound to another immutable bundle")
        for pending_id, pending in state["jobs"].items():
            if pending["state"] != "running":
                continue
            receipt_path = root / pending_id / "receipt.json"
            if not receipt_path.is_file():
                raise NeedsReview("Unacknowledged expert execution; recover its receipt before redispatch")
            received = load_json(receipt_path)
            if received["request_id"] != pending_id or received["worker_spec_sha256"] != digest(spec):
                raise Invalid("Recovered expert receipt identity differs")
            if received["state"] == "completed" and received["prediction_files"] != tree_manifest(receipt_path.parent / "prediction"):
                raise Invalid("Recovered expert prediction changed")
            pending.update(state=received["state"], wall_seconds=received["wall_seconds"], receipt_sha256=digest(received))
            write_json(state_path, state)
        previous = state["jobs"].get(request_id)
        if previous:
            receipt = load_json(root / request_id / "receipt.json")
            if digest(receipt) != previous["receipt_sha256"]:
                raise Invalid("Expert receipt changed")
            if receipt["state"] == "completed" and receipt["prediction_files"] != tree_manifest(root / request_id / "prediction"):
                raise Invalid("Expert prediction changed")
            return receipt
        if len(state["jobs"]) >= spec["max_jobs"]:
            raise LimitReached("Worker job budget reached")
        if spec["kind"] == "official_command":
            used = sum(j.get("wall_seconds", 0) for j in state["jobs"].values())
            if used + spec["job_timeout_seconds"] > spec["authorization"]["gpu_window_seconds"]:
                raise LimitReached("Worker reservation exceeds the authorized experiment window")
        directory = root / request_id
        directory.mkdir(parents=True, mode=0o700)
        state["jobs"][request_id] = {"state": "running", "started_epoch": time.time()}
        write_json(state_path, state)
        started = time.time()
        prediction = directory / "prediction"
        error, returncode = None, 0
        adapter_usage = None
        try:
            if spec["kind"] == "fixture":
                fixed_fallback(sample.manifest, prediction, {"kind": "fixed-v1", "depth_metres": 1.0})
            else:
                # Mapping paths and authentication are deployment-owned, not Git data.
                adapter_root = Path(os.environ.get(spec["adapter_root_env"], "")).resolve()
                if not os.environ.get(spec["adapter_root_env"]):
                    raise Invalid("Deployment expert adapter root is unavailable")
                for name, expected in spec["adapter_files"].items():
                    if file_hash(inside(adapter_root, name)) != expected:
                        raise Invalid("Expert adapter changed")
                script = inside(adapter_root, spec["entrypoint"])
                if spec["entrypoint"] not in spec["adapter_files"]:
                    raise Invalid("Expert entrypoint must be hash-pinned")
                weights = Path(os.environ.get(spec["weights_path_env"], ""))
                if not weights.is_file() or file_hash(weights) != spec["identity"]["weights_sha256"]:
                    raise Invalid("Expert checkpoint is unavailable or changed")
                python = Path(os.environ.get(spec["python_env"], ""))
                if not python.is_file():
                    raise Invalid("Expert runtime is unavailable")
                prediction.mkdir(mode=0o700)
                # The reviewed expert adapter, unlike generated Agent code, is
                # trusted. It must pass the separate causal/full-pipeline test.
                process = offline_command([str(python), str(script), "--sample", str(sample_path),
                                           "--weights", str(weights), "--output", str(prediction)],
                                          cwd=adapter_root, log=directory / "worker.log",
                                          timeout=min(spec["job_timeout_seconds"], spec["deadline_epoch"] - time.time()),
                                          read_only=[python.parent.parent, adapter_root, sample_path.parent, weights],
                                          writable=[prediction])
                returncode = process["returncode"]
                if returncode:
                    raise Invalid("Expert adapter failed")
                validate_prediction(sample.manifest, prediction)
                adapter_usage = load_json(prediction / "adapter-receipt.json")
                if adapter_usage.get("schema") != "avb.expert-usage.v1" or adapter_usage.get("expert_identity_sha256") != digest(spec["identity"]) or adapter_usage.get("sample_sha256") != sample.sha256:
                    raise Invalid("Expert complete-pipeline usage receipt is missing or mismatched")
                from .common import integer
                integer(adapter_usage.get("gpu_forwards"), "all physical expert forwards")
        except (Invalid, ValueError, OSError, subprocess.TimeoutExpired) as failure:
            error = type(failure).__name__ + ": " + str(failure)[:500]
        receipt = {"schema": "avb.expert-receipt.v1", "request_id": request_id, "request_sha256": digest(request),
                   "worker_spec_sha256": digest(spec), "sample_sha256": sample.sha256,
                   "expert_identity_sha256": digest(spec["identity"]), "synthetic": spec["kind"] == "fixture",
                   "state": "failed" if error else "completed", "error": error, "returncode": returncode,
                   "wall_seconds": time.time() - started,
                   "prediction_files": {} if error else tree_manifest(prediction),
                   "gpu_forwards": 0 if spec["kind"] == "fixture" else adapter_usage.get("gpu_forwards") if adapter_usage else None,
                   "adapter_usage": adapter_usage,
                   "resource_lifecycle_actions": 0}
        write_json(directory / "receipt.json", receipt, immutable=True)
        state["jobs"][request_id] = {"state": receipt["state"], "wall_seconds": receipt["wall_seconds"], "receipt_sha256": digest(receipt)}
        write_json(state_path, state)
        return receipt


def verify_worker_results(bundle_path, results_path):
    """Read-only validation of all original receipts, including failed jobs.

    This does not check an execution deadline or require a new inference permit:
    already finished work must remain collectable after a hold or expiry.
    """
    from .allocation import expert_bundle_identity
    bundle_path, results_path = Path(bundle_path).resolve(), Path(results_path).resolve()
    identity, spec = expert_bundle_identity(bundle_path)
    header = load_json(bundle_path / "bundle.json")
    if {k: v for k, v in tree_manifest(bundle_path).items() if k != "bundle.json"} != header["files"]:
        raise Invalid("Expert bundle files changed")
    receipts = {}
    for row in identity["requests"]:
        request_id = row["request_id"]
        request = load_json(bundle_path / "requests" / (request_id + ".json"))
        path = results_path / request_id / "receipt.json"
        if not path.is_file():
            raise NeedsReview("Waiting for an original expert receipt; no redispatch is allowed")
        receipt = load_json(path)
        expected = {"schema": "avb.expert-receipt.v1", "request_id": request_id,
                    "request_sha256": request_id, "worker_spec_sha256": digest(spec),
                    "sample_sha256": row["sample_sha256"],
                    "expert_identity_sha256": row["expert_identity_sha256"]}
        if any(receipt.get(k) != v for k, v in expected.items()):
            raise Invalid("Original expert receipt identity differs")
        if receipt.get("state") not in {"completed", "failed"}:
            raise NeedsReview("Expert request is not terminal")
        sample = Sample(inside(bundle_path, request["sample_path"]))
        if sample.sha256 != row["sample_sha256"]:
            raise Invalid("Original expert public input changed")
        if receipt["state"] == "completed":
            prediction = path.parent / "prediction"
            if tree_manifest(prediction) != receipt["prediction_files"]:
                raise Invalid("Original expert prediction changed")
            validate_prediction(sample.manifest, prediction)
        receipts[request_id] = {"receipt_sha256": file_hash(path), "state": receipt["state"]}
    return {"bundle_sha256": identity["bundle_sha256"], "receipts": receipts}


def import_results(root, bundle_path, results_path, destination):
    """Verify a complete expert bundle and seal it for the shared evaluator."""
    locked, _, samples = open_campaign(root)
    bundle_path, results_path, destination = Path(bundle_path).resolve(), Path(results_path).resolve(), Path(destination).resolve()
    bundle = load_json(bundle_path / "bundle.json")
    if bundle["campaign"] != locked["campaign"] or destination.exists():
        raise Invalid("Expert result campaign differs, or destination already exists")
    verify_worker_results(bundle_path, results_path)
    spec = load_json(bundle_path / "worker-spec.json")
    if digest(spec) != bundle["worker_spec_sha256"]:
        raise Invalid("Expert spec changed")
    by_hash = {s.sha256: s for s in samples.values()}
    staged = []
    for request_id in bundle["requests"]:
        request = load_json(bundle_path / "requests" / (request_id + ".json"))
        if digest(request) != request_id or request["sample_sha256"] not in by_hash:
            raise Invalid("Expert request input differs from the campaign")
        receipt = load_json(results_path / request_id / "receipt.json")
        if receipt["state"] not in {"completed", "failed"} or receipt["request_id"] != request_id or receipt["request_sha256"] != digest(request) or receipt["worker_spec_sha256"] != digest(spec):
            raise NeedsReview("Expert bundle has a missing or mismatched terminal receipt")
        if receipt["expert_identity_sha256"] != request["expert_identity_sha256"] or receipt["sample_sha256"] != request["sample_sha256"]:
            raise Invalid("Expert output identity differs")
        if receipt["state"] == "completed":
            predicted = results_path / request_id / "prediction"
            if receipt["prediction_files"] != tree_manifest(predicted):
                raise Invalid("Expert output changed after receipt")
            validate_prediction(by_hash[request["sample_sha256"]].manifest, predicted)
        staged.append((request_id, request, receipt))
    destination.mkdir(parents=True, mode=0o700)
    members = []
    for request_id, request, receipt in staged:
        sample = by_hash[request["sample_sha256"]]
        definition = {"sample_id": sample.manifest["id"], "sample_sha256": sample.sha256,
                      "task_id": sample.manifest["task_id"], "source_family": sample.manifest["source_family"],
                      "split": sample.manifest["split"], "arm": request["arm"], "repeat": 0,
                      "expert_identity_sha256": request["expert_identity_sha256"]}
        job = digest({"campaign": locked["campaign"], "expert": definition})
        out = destination / "trials" / job
        out.mkdir(parents=True, mode=0o700)
        write_json(out / "worker-receipt.json", receipt, immutable=True)
        submission = None
        if receipt["state"] == "completed":
            shutil.copytree(results_path / request_id / "prediction", out / "submission")
            predicted = {"job": job, "sample_sha256": sample.sha256,
                         "expert_identity_sha256": request["expert_identity_sha256"], "files": tree_manifest(out / "submission")}
            write_json(out / "submission-seal.json", predicted, immutable=True)
            submission = {"seal_sha256": file_hash(out / "submission-seal.json"), "files": predicted["files"]}
        members.append({"job": job, "definition": definition, "state": receipt["state"], "detail": receipt["error"],
                        "submission": submission, "worker_receipt_sha256": file_hash(out / "worker-receipt.json"),
                        "usage": {"usd_micros": 0, "gpu_forwards": receipt["gpu_forwards"], "wall_seconds": receipt["wall_seconds"],
                                  "cost_scope": "No API cost; machine uptime and storage are accounted separately"}})
    sealed = {"schema": "avb.expert-seal.v1", "campaign": locked["campaign"], "worker_spec_sha256": digest(spec),
              "expert_identity_sha256": digest(spec["identity"]), "synthetic": spec["kind"] == "fixture",
              "bundle_sha256": file_hash(bundle_path / "bundle.json"), "planned_trials": len(members), "members": members}
    write_json(destination / "expert-seal.json", sealed, immutable=True)
    return {"sealed_trials": len(members), "expert_seal_sha256": file_hash(destination / "expert-seal.json")}


def reuse_results(root, original_campaign, original_results, destination):
    """Reuse exact, sealed same-input expert outputs without another forward.

    The old campaign, receipts and predictions retain their identity. Only the
    new comparison membership is created, with explicit provenance and zero new
    inference usage. Changed inputs or expert versions are never cache hits.
    """
    from .evaluation import combined_members, verified_seal
    locked, _, samples = open_campaign(root)
    old_locked, old_seal = verified_seal(original_campaign)
    original_results, destination = Path(original_results).resolve(), Path(destination).resolve()
    if destination.exists():
        raise Invalid("Reused expert destination must be new")
    old = load_json(original_results / "expert-seal.json")
    combined_members(Path(original_campaign).resolve(), old_locked, old_seal, [original_results], require_complete=False)
    if old["synthetic"] != (locked["config"]["mode"] == "synthetic"):
        raise Invalid("Cannot reuse synthetic outputs for real experiments")
    by_hash = {s.sha256: s for s in samples.values()}
    chosen = [m for m in old["members"] if m["definition"]["sample_sha256"] in by_hash]
    if {m["definition"]["sample_sha256"] for m in chosen} != set(by_hash):
        raise Invalid("Original expert outputs do not cover the exact new inputs")
    for member in chosen:
        d = member["definition"]
        if locked["config"]["mode"] != "synthetic" and locked["config"].get("expert_plan", {}).get(d["task_id"], {}).get(d["arm"]) != d["expert_identity_sha256"]:
            raise Invalid("Cannot reuse a changed expert identity")
        if member["state"] == "completed":
            validate_prediction(by_hash[d["sample_sha256"]].manifest, original_results / "trials" / member["job"] / "submission")
    destination.mkdir(parents=True, mode=0o700)
    members = []
    for member in chosen:
        definition = member["definition"]
        job = digest({"campaign": locked["campaign"], "expert": definition})
        source = original_results / "trials" / member["job"]
        out = destination / "trials" / job
        out.mkdir(parents=True, mode=0o700)
        shutil.copyfile(source / "worker-receipt.json", out / "worker-receipt.json")
        evidence = {"original_campaign": old_locked["campaign"], "original_job": member["job"],
                    "original_expert_seal_sha256": file_hash(original_results / "expert-seal.json"),
                    "original_worker_receipt_sha256": member["worker_receipt_sha256"],
                    "original_submission": member["submission"], "new_gpu_forwards": 0}
        write_json(out / "reuse-evidence.json", evidence, immutable=True)
        submission = None
        if member["state"] == "completed":
            shutil.copytree(source / "submission", out / "submission")
            predicted = {"job": job, "sample_sha256": definition["sample_sha256"],
                         "expert_identity_sha256": definition["expert_identity_sha256"],
                         "files": tree_manifest(out / "submission"), "reuse_evidence_sha256": digest(evidence)}
            write_json(out / "submission-seal.json", predicted, immutable=True)
            submission = {"seal_sha256": file_hash(out / "submission-seal.json"), "files": predicted["files"]}
        members.append({**member, "job": job, "submission": submission,
                        "usage": {"usd_micros": 0, "gpu_forwards": 0, "wall_seconds": 0,
                                  "reused_prediction": True, "original_usage": member["usage"],
                                  "reuse_evidence_sha256": digest(evidence)}})
    artifact = {**old, "campaign": locked["campaign"], "planned_trials": len(members), "members": members,
                "reuse_source_campaign": old_locked["campaign"], "new_gpu_forwards": 0}
    write_json(destination / "expert-seal.json", artifact, immutable=True)
    return {"reused_trials": len(members), "new_gpu_forwards": 0,
            "expert_seal_sha256": file_hash(destination / "expert-seal.json")}
