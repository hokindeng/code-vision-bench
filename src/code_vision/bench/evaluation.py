"""Independent, post-seal evaluator bridge; never invoked from Agent tools.

Official scorers must supply their own frozen adapters and aggregation. The
built-in fixture evaluator checks engineering contracts only, not vision skill.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

from .common import Invalid, NeedsReview, digest, file_hash, inside, load_json, tree_manifest, write_json
from .manifest import Sample
from .process import offline_command
from .tasks import validate_prediction


def verified_seal(root):
    root = Path(root).resolve()
    seal = load_json(root / "prediction-seal.json")
    locked = load_json(root / "locked.json")
    if seal.get("schema") != "avb.prediction-seal.v1" or seal["campaign"] != locked["campaign"]:
        raise Invalid("Predictions must be sealed before independent evaluation")
    if (
        file_hash(root / "locked.json") != seal["locked_sha256"]
        or len(seal["members"]) != locked["config"]["planned_trials"]
    ):
        raise Invalid("Sealed denominator changed")
    expected = {digest({"campaign": locked["campaign"], "definition": x}) for x in locked["trials"]}
    if {m["job"] for m in seal["members"]} != expected or len({m["job"] for m in seal["members"]}) != len(
        seal["members"]
    ):
        raise Invalid("Sealed trial identities changed")
    for member in seal["members"]:
        if member["state"] == "completed":
            trial_root = root / "trials" / member["job"]
            if (
                not member["submission"]
                or file_hash(trial_root / "submission-seal.json") != member["submission"]["seal_sha256"]
            ):
                raise Invalid("Submission seal changed")
            if tree_manifest(trial_root / "submission") != member["submission"]["files"]:
                raise Invalid("Sealed prediction artifacts changed")
    return locked, seal


# The generator copies this function into the published tasks byte for byte.
# fmt: off
def fixed_fallback(sample, root, policy):
    """A shared legal baseline, fixed before execution and independent of GT."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    task, frames = sample["task_id"], sample["frames"]
    count = len(frames)
    if policy.get("kind") != "fixed-v1":
        raise Invalid("Failure policy must be explicitly frozen as fixed-v1")
    if task in {"V01", "V05", "V06"}:
        rows = []
        for f in frames[:count - 1 if task == "V05" else count]:
            name = f"{f['index']:06d}.npy"
            shape = (f["height"], f["width"]) + ((2,) if task == "V05" else ())
            fill = policy.get("depth_metres") if task == "V06" else 0
            if task == "V06" and (type(fill) not in (int, float) or not np.isfinite(fill) or fill <= 0):
                raise Invalid("Metric-depth failure constant must be fixed in metres")
            np.save(root / name, np.full(shape, fill, dtype=np.uint8 if task == "V01" else np.float32), allow_pickle=False)
            rows.append({"frame": f["index"], "path": name})
        prediction = {{"V01": "masks", "V05": "flows", "V06": "depths"}[task]: rows}
        if task == "V06":
            prediction["unit"] = "m"
    elif task == "V02":
        prediction = {"boxes": [{"frame": i, "box": sample["inputs"]["initial_box"]} for i in range(count)]}
    elif task == "V03":
        prediction = {"frame_count": count, "detections": []}
    elif task == "V04":
        queries = sample["inputs"]["queries"]
        xy = np.asarray([[q["x"], q["y"]] for q in queries], dtype=np.float32)
        np.save(root / "tracks.npy", np.repeat(xy[:, None, :], count, axis=1), allow_pickle=False)
        np.save(root / "occluded.npy", np.ones((len(queries), count), dtype=bool), allow_pickle=False)
        prediction = {"tracks": "tracks.npy", "occluded": "occluded.npy", "query_ids": [q["id"] for q in queries]}
    elif task == "V07":
        prediction = {"convention": "camera_to_world", "poses": [
            {"frame": f["index"], "timestamp_s": f["timestamp_s"], "matrix": np.eye(4).tolist()} for f in frames]}
    elif task == "V08":
        prediction = {"count": 0.0}
    elif task == "V09":
        prediction = {"moments": []}
    else:
        raise Invalid("Unsupported fallback task")
    write_json(root / "prediction.json", prediction, immutable=True)
    validate_prediction(sample, root)
    return tree_manifest(root)
# fmt: on


def check_annotations(path, refs):
    """Open GT only in this separate evaluation stage, after verified_seal()."""
    path = Path(path).resolve()
    obj = load_json(path)
    if obj.get("schema") != "avb.annotations.v1" or not isinstance(obj.get("samples"), list):
        raise Invalid("Independent annotation manifest required")
    samples = {}
    for item in obj["samples"]:
        if set(item) != {"sample_sha256", "files", "metadata"} or item["sample_sha256"] in samples:
            raise Invalid("Invalid or repeated annotation entry")
        for name, expected in item["files"].items():
            if file_hash(inside(path.parent, name)) != expected:
                raise Invalid("Annotation identity changed")
        samples[item["sample_sha256"]] = item
    if set(samples) != set(refs):
        raise Invalid("Annotations must cover exactly the frozen public samples")
    return {"manifest": str(path), "sha256": file_hash(path), "samples": samples}


def combined_members(root, locked, seal, experts, *, require_complete=True):
    members = [(m, root) for m in seal["members"]]
    keys = set()
    for directory in experts or []:
        directory = Path(directory).resolve()
        peer = load_json(directory / "expert-seal.json")
        if (
            peer.get("schema") != "avb.expert-seal.v1"
            or peer["campaign"] != locked["campaign"]
            or len(peer["members"]) != peer["planned_trials"]
        ):
            raise Invalid("Expert seal differs from this campaign")
        if peer["synthetic"] != (locked["config"]["mode"] == "synthetic"):
            raise Invalid("Synthetic and real experts cannot be mixed")
        for member in peer["members"]:
            if member["state"] not in {"completed", "failed"}:
                raise NeedsReview("Unresolved expert cannot enter independent scoring")
            definition = member["definition"]
            key = (definition["sample_sha256"], definition["arm"])
            if key in keys or definition["arm"] not in {"E1", "E2"} or definition["repeat"] != 0:
                raise Invalid("Duplicate or invalid expert comparison member")
            keys.add(key)
            if definition["expert_identity_sha256"] != peer["expert_identity_sha256"]:
                raise Invalid("Expert identity changed within its seal")
            if (
                locked["config"]["mode"] != "synthetic"
                and locked["config"].get("expert_plan", {}).get(definition["task_id"], {}).get(definition["arm"])
                != peer["expert_identity_sha256"]
            ):
                raise Invalid("Unplanned expert cannot enter the comparison")
            trial = directory / "trials" / member["job"]
            if member.get("usage", {}).get("reused_prediction"):
                if (
                    digest(load_json(trial / "reuse-evidence.json")) != member["usage"].get("reuse_evidence_sha256")
                    or member["usage"].get("gpu_forwards") != 0
                ):
                    raise Invalid("Expert reuse provenance or new inference usage changed")
            if file_hash(trial / "worker-receipt.json") != member["worker_receipt_sha256"]:
                raise Invalid("Expert worker receipt changed")
            if member["state"] == "completed" and (
                file_hash(trial / "submission-seal.json") != member["submission"]["seal_sha256"]
                or tree_manifest(trial / "submission") != member["submission"]["files"]
            ):
                raise Invalid("Sealed expert prediction changed")
            members.append((member, directory))
    if require_complete and locked["config"]["mode"] == "formal":
        expected = {
            (s["sha256"], arm)
            for s in locked["samples"]
            for arm in locked["config"]
            .get("expert_plan", {})
            .get(Sample(s["path"], verify_files=False).manifest["task_id"], {})
        }
        if not expected or keys != expected:
            raise NeedsReview("Formal comparison requires every predeclared same-input expert, including failures")
    return members


def evaluate(root, output, *, scorer_spec=None, annotations=None, experts=None, global_release=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    locked, seal = verified_seal(root)
    members = combined_members(root, locked, seal, experts)
    global_release_sha256 = None
    if locked["config"]["mode"] == "formal" and locked["config"].get("native_codex_workspace") is True:
        from .native_formal_scoring import require_global_release

        global_release_sha256 = require_global_release(root, locked, seal, members, global_release)
    if output.exists() or root == output or root in output.parents:
        raise Invalid("Evaluator output must be a new directory outside the Agent campaign")
    refs = {r["sha256"]: r for r in locked["samples"]}
    if scorer_spec is None:
        if locked["config"]["mode"] != "synthetic":
            raise Invalid("Real benchmarks require a frozen official scorer adapter")
        output.mkdir(parents=True, mode=0o700)
        rows = []
        for member, member_root in members:
            definition = member["definition"]
            if member["state"] == "completed":
                sample = Sample(refs[definition["sample_sha256"]]["path"], verify_files=False)
                validate_prediction(sample.manifest, member_root / "trials" / member["job"] / "submission")
            rows.append(
                {
                    "job": member["job"],
                    **definition,
                    "state": member["state"],
                    "contract_valid": member["state"] == "completed",
                    "official_score": None,
                    "usd_micros": member["usage"]["usd_micros"],
                }
            )
        result = {
            "schema": "avb.engineering-evaluation.v1",
            "campaign": locked["campaign"],
            "prediction_seal_sha256": file_hash(root / "prediction-seal.json"),
            "synthetic": True,
            "official_benchmark_result": False,
            "planned_trials": len(rows),
            "valid_trials": sum(r["contract_valid"] for r in rows),
            "records": rows,
        }
        write_json(output / "evaluation.json", result, immutable=True)
        return result
    spec_path = Path(scorer_spec).resolve()
    spec = load_json(spec_path)
    if spec.get("schema") != "avb.scorer.v1" or spec.get("kind") != "official_command":
        raise Invalid("A versioned official scorer spec is required")
    if digest(spec["contract"]) != locked["config"].get("evaluation_contract_sha256"):
        raise Invalid("Scoring and failure rules were not frozen before predictions")
    contract = spec["contract"]
    if (
        contract.get("aggregation") not in {"official", "protocol_defined"}
        or not contract.get("source_commit")
        or not contract.get("license")
    ):
        raise Invalid("Frozen aggregation, source identity and license must be documented")
    result_kind = contract.get("result_kind", "unverified_protocol")
    if result_kind not in {"official_benchmark", "research_protocol", "unverified_protocol"}:
        raise Invalid("Unknown scorer result classification")
    for name, expected in contract["source_files"].items():
        if file_hash(inside(spec_path.parent, name)) != expected:
            raise Invalid("Scorer implementation changed")
    if not annotations:
        raise Invalid("Explicit independent annotation manifest required")
    gt = check_annotations(annotations, refs)
    if contract.get("annotation_manifest_sha256", gt["sha256"]) != gt["sha256"]:
        raise Invalid("Annotation manifest differs from the predeclared scoring contract")
    output.mkdir(parents=True, mode=0o700)
    requests = []
    for member, member_root in members:
        definition = member["definition"]
        sample = Sample(refs[definition["sample_sha256"]]["path"], verify_files=False)
        if member["state"] == "completed":
            prediction = member_root / "trials" / member["job"] / "submission"
            validate_prediction(sample.manifest, prediction)
            fallback = False
        else:
            policy = contract["failure_policies"][definition["task_id"]]
            prediction = output / "fallbacks" / member["job"]
            fixed_fallback(sample.manifest, prediction, policy)
            fallback = True
        requests.append(
            {
                "job": member["job"],
                "definition": definition,
                "state": member["state"],
                "sample_manifest": str(sample.path),
                "prediction_root": str(prediction),
                "prediction_files": tree_manifest(prediction),
                "fallback": fallback,
            }
        )
    request = {
        "schema": "avb.evaluation-request.v1",
        "campaign": locked["campaign"],
        "prediction_seal_sha256": file_hash(root / "prediction-seal.json"),
        "contract": contract,
        "annotations": gt,
        "members": requests,
        "planned_trials": len(requests),
    }
    request_path = output / "request.json"
    write_json(request_path, request, immutable=True)
    script = inside(spec_path.parent, contract["entrypoint"])
    if contract["entrypoint"] not in contract["source_files"]:
        raise Invalid("Scorer entrypoint must be covered by its source manifest")
    python = Path(spec["python"]).absolute()
    if not python.is_file():
        raise Invalid("Frozen scorer Python environment is unavailable")
    # A trusted, reviewed adapter receives only explicit paths. No shell or API
    # credentials are inherited, and GT is never put in Inspect's task dataset.
    command = [str(python)] + (["-I"] if spec.get("isolated_python") else [])
    command += [str(script), "--request", str(request_path), "--output", str(output / "scores.json")]
    process = offline_command(
        command,
        cwd=spec_path.parent,
        log=output / "scorer.log",
        timeout=spec.get("timeout_seconds", 3600),
        devices="minimal",
    )
    write_json(
        output / "scorer-receipt.json",
        {
            **process,
            "request_sha256": file_hash(request_path),
            "contract_sha256": digest(contract),
            "python_sha256": file_hash(python),
        },
        immutable=True,
    )
    if process["returncode"]:
        raise NeedsReview("Official scorer failed; no partial ranking is accepted")
    scores = load_json(output / "scores.json")
    validate_scores(scores, request)
    result = {
        "schema": "avb.evaluation.v1",
        "campaign": locked["campaign"],
        "prediction_seal_sha256": request["prediction_seal_sha256"],
        "contract_sha256": digest(contract),
        "scores_sha256": file_hash(output / "scores.json"),
        "planned_trials": len(requests),
        "failed_trials": sum(x["fallback"] for x in requests),
        "scores": scores,
        "expert_failures": sum(m["state"] != "completed" for m, _ in members if m["definition"]["arm"] in {"E1", "E2"}),
        "result_kind": result_kind,
        "official_benchmark_result": result_kind == "official_benchmark",
        "synthetic": locked["config"]["mode"] == "synthetic",
    }
    if result["synthetic"]:
        result["official_benchmark_result"] = False
    if global_release_sha256 is not None:
        result["global_prediction_release_sha256"] = global_release_sha256
    write_json(output / "evaluation.json", result, immutable=True)
    return result


def validate_scores(scores, request):
    if scores.get("schema") != "avb.scores.v1" or scores.get("campaign") != request["campaign"]:
        raise Invalid("Scorer result identity differs")
    records = scores.get("records")
    if not isinstance(records, list) or len(records) != request["planned_trials"]:
        raise Invalid("Scorer omitted planned trials")
    if {x["job"] for x in records} != {x["job"] for x in request["members"]} or len({x["job"] for x in records}) != len(
        records
    ):
        raise Invalid("Scorer changed the planned denominator")
    from .common import finite

    expected_members = {m["job"]: m["definition"] for m in request["members"]}
    metrics = request["contract"].get("metrics", {})
    for row in records:
        if not row.get("metric"):
            raise Invalid("Scorer metric identity missing")
        task_id = expected_members[row["job"]]["task_id"]
        if row["metric"] != metrics.get(task_id):
            raise Invalid("Scorer changed the predeclared primary metric")
        finite(row.get("value"), "scorer value including fallback")
    # Never silently replace non-linear official aggregation by per-video means.
    aggregates = scores.get("aggregates")
    if not isinstance(aggregates, list) or not aggregates:
        raise Invalid("Official aggregate results are required")
    expected = Counter(
        (m["definition"]["task_id"], m["definition"]["arm"], m["definition"]["repeat"]) for m in request["members"]
    )
    if len(aggregates) != len(expected):
        raise Invalid("Scorer aggregation groups changed")
    if len({(r.get("task_id"), r.get("arm"), r.get("repeat")) for r in aggregates}) != len(aggregates):
        raise Invalid("Scorer repeated an aggregation group")
    for row in aggregates:
        key = (row.get("task_id"), row.get("arm"), row.get("repeat"))
        if expected.get(key) != row.get("denominator"):
            raise Invalid("Scorer aggregate denominator changed")
        if row.get("metric") != metrics.get(row.get("task_id")):
            raise Invalid("Scorer aggregate metric changed")
        finite(row.get("value"), "official aggregate")
    cohorts = scores.get("cohort_aggregates")
    required = any(m["definition"].get("split") == "official-audit" for m in request["members"])
    if required and not isinstance(cohorts, list):
        raise Invalid("Official-audit scores must preserve separate exposure cohorts")
    if cohorts is not None:
        expected_cohorts = Counter(
            (m["definition"]["task_id"], m["definition"]["arm"], m["definition"]["repeat"], m["definition"]["split"])
            for m in request["members"]
        )
        keys = [(r.get("task_id"), r.get("arm"), r.get("repeat"), r.get("split")) for r in cohorts]
        if len(keys) != len(set(keys)) or set(keys) != set(expected_cohorts):
            raise Invalid("Scorer omitted, duplicated or relabeled an exposure cohort")
        for row, key in zip(cohorts, keys):
            if row.get("denominator") != expected_cohorts[key] or row.get("metric") != metrics[key[0]]:
                raise Invalid("Scorer exposure-cohort denominator or metric changed")
            finite(row.get("value"), "exposure-cohort aggregate")


def report(evaluation_path, output):
    result = load_json(evaluation_path)
    lines = ["# Agent Video Vision Bench run report", "", f"Campaign: `{result['campaign']}`", ""]
    if result.get("synthetic"):
        lines += [
            "**Synthetic engineering validation only. No real-model or official benchmark claim.**",
            "",
            f"Complete denominator: {result['planned_trials']}; valid predictions: {result.get('valid_trials', 'see scorer records')}.",
            "",
        ]
    else:
        if not result.get("official_benchmark_result"):
            lines += ["**Frozen research protocol results; not an official leaderboard submission.**", ""]
        lines += [
            f"Complete denominator: {result['planned_trials']}; frozen fallbacks: {result['failed_trials']}.",
            "",
            "| Protocol | Arm | Repeat | Metric | Frozen aggregate | Denominator |",
            "|---|---|---:|---|---:|---:|",
        ]
        for row in result["scores"]["aggregates"]:
            lines.append(
                f"| {row['task_id']} | {row['arm']} | {row['repeat']} | {row['metric']} | {row['value']:.6g} | {row['denominator']} |"
            )
        cohorts = result["scores"].get("cohort_aggregates", [])
        if any(r["split"] == "official-audit" for r in cohorts):
            lines += [
                "",
                "**Official-audit members include historical or unresolved exposure; only the sealed-confirmation table is confirmation evidence.**",
                "",
                "| Cohort | Protocol | Arm | Repeat | Metric | Aggregate | Denominator |",
                "|---|---|---|---:|---|---:|---:|",
            ]
            for row in cohorts:
                lines.append(
                    f"| {row['split']} | {row['task_id']} | {row['arm']} | {row['repeat']} | {row['metric']} | {row['value']:.6g} | {row['denominator']} |"
                )
        lines += ["", "Source-cluster uncertainty and expert health checks are required before scientific ranking."]
    from .common import atomic_write

    atomic_write(output, "\n".join(lines) + "\n", immutable=True)
    return {"report_sha256": file_hash(output)}
