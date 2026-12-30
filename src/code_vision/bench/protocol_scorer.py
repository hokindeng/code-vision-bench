"""Build and execute a standalone, frozen, offline protocol scorer bundle."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import sys

from .common import (
    Invalid,
    atomic_write,
    digest,
    environment_identity,
    file_hash,
    inside,
    load_json,
    tree_manifest,
    write_json,
)
from .manifest import Sample
from .protocol_metrics import AnnotationReader, ProtocolMetrics
from .protocol_settings import validate_settings
from .references import reference_identity, verify_references
from .tasks import TASKS


BUNDLED_MODULES = (
    "__init__.py",
    "common.py",
    "tasks.py",
    "manifest.py",
    "reference_lock.py",
    "references.py",
    "protocol_settings.py",
    "protocol_metrics.py",
    "protocol_scorer.py",
)
ENTRYPOINT = """from pathlib import Path
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from code_vision_scorer.protocol_scorer import main
main(Path(__file__).resolve().parent)
"""


def build_scorer(output, references, settings_document, annotations, failure_policies):
    """Must run in the intended scorer venv, before campaign preparation."""
    settings = validate_settings(settings_document)
    identities = reference_identity(settings)
    verify_references(references, settings)
    if set(failure_policies) != set(settings):
        raise Invalid("Freeze exactly one failure policy per configured protocol")
    for task, policy in failure_policies.items():
        if policy.get("kind") != "fixed-v1" or set(policy) != ({"kind", "depth_metres"} if task == "V06" else {"kind"}):
            raise Invalid("Unknown protocol failure policy")
        if task == "V06":
            from .common import finite

            if finite(policy["depth_metres"], "fixed metric-depth fallback") <= 0:
                raise Invalid("Positive metric-depth failure constant required")
    annotations = Path(annotations).resolve()
    gt = load_json(annotations)
    if gt.get("schema") != "avb.annotations.v1" or not gt.get("samples"):
        raise Invalid("Prepare an independent annotation manifest first")
    sample_ids = set()
    annotation_tasks = set()
    for record in gt["samples"]:
        if record["sample_sha256"] in sample_ids:
            raise Invalid("Repeated annotation sample")
        sample_ids.add(record["sample_sha256"])
        reader = AnnotationReader(annotations.parent, record)
        task = reader.payload.get("task_id")
        if task not in settings or reader.payload.get("protocol_sha256") != digest(settings[task]):
            raise Invalid("Annotation and scorer protocol settings differ")
        annotation_tasks.add(task)
        for name in record["files"]:
            reader.path(name)
    if annotation_tasks != set(settings):
        raise Invalid("Scorer task set differs from prepared annotations")
    import importlib.util

    requirements = {"V01": ["skimage", "cv2"], "V03": ["scipy"], "V06": ["torch"]}
    if any(importlib.util.find_spec(module) is None for task in settings for module in requirements.get(task, [])):
        raise Invalid("Install the independent scorer dependencies before freezing this bundle")
    if "V06" in settings:
        import torch

        if torch.version.cuda is not None:
            raise Invalid("Use the separate CPU-only scorer environment")
    output = Path(output).resolve()
    if output.exists():
        raise Invalid("Scorer bundle must be a new directory; never replace a frozen scorer")
    output.mkdir(parents=True, mode=0o700)
    for name in BUNDLED_MODULES:
        atomic_write(
            output / "code" / "code_vision_scorer" / name, (Path(__file__).parent / name).read_bytes(), immutable=True
        )
    for source, info in identities.items():
        for name in info["files"]:
            atomic_write(
                output / "references" / source / name,
                inside(references, source + "/" + name).read_bytes(),
                immutable=True,
            )
    environment = environment_identity()
    write_json(output / "environment.json", environment, immutable=True)
    atomic_write(output / "scorer_entry.py", ENTRYPOINT, immutable=True)
    sources = {name: record["sha256"] for name, record in tree_manifest(output).items()}
    contract = {
        "aggregation": "protocol_defined",
        "result_kind": "research_protocol",
        "source_commit": {k: v["commit"] for k, v in identities.items()},
        "license": {k: v["license"] for k, v in identities.items()},
        "source_files": sources,
        "entrypoint": "scorer_entry.py",
        "failure_policies": failure_policies,
        "metrics": {t: TASKS[t].metric for t in settings},
        "protocol_settings": settings_document,
        "references": identities,
        "environment": environment,
        "annotation_manifest_sha256": file_hash(annotations),
        "sample_sha256s": sorted(sample_ids),
        "notes": [
            "Complete frozen input subset; not an official full leaderboard submission.",
            "Official numeric kernels where identified; explicit AVB full-video settings and failure denominators.",
            "VideoFlow reference license remains unresolved; no third-party source is vendored in Git.",
        ],
    }
    spec = {
        "schema": "avb.scorer.v1",
        "kind": "official_command",
        "python": str(Path(sys.executable).absolute()),
        "isolated_python": True,
        "timeout_seconds": 3600,
        "contract": contract,
    }
    write_json(output / "scorer.json", spec, immutable=True)
    return {
        "scorer_spec": str(output / "scorer.json"),
        "evaluation_contract_sha256": digest(contract),
        "tasks": sorted(settings),
        "samples": len(sample_ids),
        "source_files": len(sources),
        "execution_enabled": False,
        "result_kind": contract["result_kind"],
    }


def score_request(bundle, request_path, output):
    bundle = Path(bundle).resolve()
    spec = load_json(bundle / "scorer.json")
    contract = spec["contract"]
    request = load_json(request_path, max_bytes=128_000_000)
    if request.get("schema") != "avb.evaluation-request.v1" or request["contract"] != contract:
        raise Invalid("Evaluation request differs from the frozen scorer contract")
    for name, expected in contract["source_files"].items():
        if file_hash(inside(bundle, name)) != expected:
            raise Invalid("Frozen scorer bytes changed")
    if environment_identity() != contract["environment"]:
        raise Invalid("Frozen scorer environment changed")
    settings = validate_settings(contract["protocol_settings"])
    verify_references(bundle / "references", settings)
    annotation_info = request["annotations"]
    annotation_path = Path(annotation_info["manifest"])
    if (
        file_hash(annotation_path) != contract["annotation_manifest_sha256"]
        or annotation_info["sha256"] != contract["annotation_manifest_sha256"]
    ):
        raise Invalid("Annotation manifest was changed after protocol freeze")
    annotations = load_json(annotation_path)
    annotation_records = {r["sample_sha256"]: r for r in annotations["samples"]}
    if annotation_records != annotation_info["samples"] or set(annotation_records) != set(contract["sample_sha256s"]):
        raise Invalid("Frozen annotation members changed")
    members = request["members"]
    if (
        len(members) != request["planned_trials"]
        or len({r["job"] for r in members}) != len(members)
        or {r["definition"]["sample_sha256"] for r in members} != set(annotation_records)
    ):
        raise Invalid("Evaluation request lost or duplicated planned members")
    scorer = ProtocolMetrics(bundle / "references", settings)
    records, groups = [], defaultdict(list)
    for member in members:
        definition = member["definition"]
        sample = Sample(member["sample_manifest"], verify_files=False)
        if (
            sample.sha256 != definition["sample_sha256"]
            or sample.manifest["task_id"] != definition["task_id"]
            or sample.manifest["split"] != definition["split"]
            or sample.manifest["source_family"] != definition["source_family"]
        ):
            raise Invalid("Public scoring sample identity changed")
        if tree_manifest(member["prediction_root"]) != member["prediction_files"]:
            raise Invalid("Prediction files changed after seal verification")
        if type(member["fallback"]) is not bool or member["fallback"] != (member["state"] != "completed"):
            raise Invalid("Failed trials require the frozen common fallback")
        annotation = AnnotationReader(annotation_path.parent, annotation_records[sample.sha256])
        result = scorer.score(sample.manifest, member["prediction_root"], annotation)
        record = {
            "job": member["job"],
            **definition,
            "metric": TASKS[definition["task_id"]].metric,
            "source_family": sample.manifest["source_family"],
            "fallback": member["fallback"],
            **result,
        }
        records.append(record)
        groups[(definition["task_id"], definition["arm"], definition["repeat"])].append(record)
    aggregates = []
    for (task, arm, repeat), rows in sorted(groups.items()):
        result = scorer.aggregate(task, rows)
        row = {
            "task_id": task,
            "arm": arm,
            "repeat": repeat,
            "metric": TASKS[task].metric,
            "protocol": settings[task]["name"],
            "denominator": len(rows),
            "source_families": len({r["source_family"] for r in rows}),
            "fallbacks": sum(r["fallback"] for r in rows),
            **result,
        }
        if task in {"V04", "V05"}:
            field = "component" if task == "V04" else "rendering"
            expected = settings[task]["components" if task == "V04" else "renderings"]
            actual = {r["statistics"][field] for r in rows}
            if actual != set(expected) and arm != "one_pass" and repeat == 0:
                raise Invalid("A configured component/rendering is missing from an evaluation group")
            # Preregistered one-pass and repeat panels may contain a single
            # input. Label their coverage; primary native/E1/E2 repeat=0
            # must retain every configured component and rendering.
            row["component_coverage"] = {
                "expected": list(expected),
                "present": sorted(actual),
                "complete": actual == set(expected),
            }
            row["components"] = [
                {"name": name, "denominator": len(subset), **scorer.aggregate(task, subset)}
                for name in expected
                if (subset := [r for r in rows if r["statistics"][field] == name])
            ]
        aggregates.append(row)
    # Recompute the official nonlinear aggregate for each recorded cohort;
    # do not average video scores or silently remove failure rows. An empty
    # confirmation subset stays absent, never a zero or a fabricated result.
    cohort_aggregates = []
    for (task, arm, repeat), rows in sorted(groups.items()):
        for split in sorted({r["split"] for r in rows}):
            subset = [r for r in rows if r["split"] == split]
            cohort_aggregates.append(
                {
                    "task_id": task,
                    "arm": arm,
                    "repeat": repeat,
                    "split": split,
                    "metric": TASKS[task].metric,
                    "denominator": len(subset),
                    "source_families": len({r["source_family"] for r in subset}),
                    "fallbacks": sum(r["fallback"] for r in subset),
                    **scorer.aggregate(task, subset),
                }
            )
    result = {
        "schema": "avb.scores.v1",
        "campaign": request["campaign"],
        "result_kind": contract["result_kind"],
        "records": records,
        "aggregates": aggregates,
        "cohort_aggregates": cohort_aggregates,
    }
    write_json(output, result, immutable=True)
    return result


def main(bundle):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    score_request(bundle, args.request, args.output)
