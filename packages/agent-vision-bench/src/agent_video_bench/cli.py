"""Finite, explicit campaign commands. No implicit cloud or model operations."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import shutil
import sys

from .common import Invalid, LimitReached, NeedsReview, canonical, environment_identity, load_json


def parser():
    p = argparse.ArgumentParser(prog="avb", description="Recoverable native-agent video evaluation")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check local runtime; never contact a model or cloud service")
    sub.add_parser("protocols", help="Print the nine numeric contracts, not completion status")
    fleet = sub.add_parser('fleet-prepare', help='Freeze disjoint node assignments and total API exposure; no inference')
    fleet.add_argument('root')
    fleet.add_argument('--plan', required=True)
    sub.add_parser('fleet-status', help='Inspect the frozen node assignments without dispatch').add_argument('root')
    binding = sub.add_parser('fleet-bind', help='Bind an actual formal suite to exactly one frozen node assignment')
    binding.add_argument('root')
    binding.add_argument('--node', required=True)
    binding.add_argument('--suite', required=True)
    suite = sub.add_parser("suite-prepare", help="Prepare explicit comparison units from configuration; no model requests")
    suite.add_argument("root")
    suite.add_argument("--plan", required=True)
    for command in ("suite-run", "suite-status", "suite-report"):
        sub.add_parser(command, help="Run or inspect the original configured suite").add_argument("root")
    pipeline = sub.add_parser("pipeline-prepare", help="Freeze an end-to-end stage graph; no model requests")
    pipeline.add_argument("root")
    pipeline.add_argument("--plan", required=True)
    for command in ("pipeline-run", "pipeline-status"):
        sub.add_parser(command, help="Run or inspect the original finite pipeline").add_argument("root")
    qualification = sub.add_parser("qualify", help="Verify complete real paired development evidence, without calls or enabling formal work")
    qualification.add_argument("--plan", required=True)
    qualification.add_argument("--output", required=True)
    combination = sub.add_parser("qualify-combine", help="Combine original qualification receipts from different frozen runtimes without inference")
    combination.add_argument("--plan", required=True)
    combination.add_argument("--output", required=True)
    analysis = sub.add_parser("analyze", help="Run preregistered source-cluster statistics on a completely sealed formal suite")
    analysis.add_argument("--plan", required=True)
    analysis.add_argument("--output", required=True)
    source_audit = sub.add_parser("source-audit", help="Check frozen source families, exact frames and sampled perceptual duplicates without GT")
    source_audit.add_argument("--plan", required=True)
    source_audit.add_argument("--output", required=True)
    settings = sub.add_parser("settings-template", help="Write explicit development scoring settings; no campaign is enabled")
    settings.add_argument("--tasks", default="V01,V02,V03,V04,V05,V06,V07,V08,V09")
    settings.add_argument("--output", required=True)
    for command in ("reference-fetch", "reference-check"):
        reference = sub.add_parser(command, help="Fetch or verify only hash-pinned public evaluator source files")
        reference.add_argument("root")
        reference.add_argument("--tasks", default="V01,V02,V03,V04,V05,V06,V07,V08,V09")
    data = sub.add_parser("data-prepare", help="Prepare complete local sources with separate public inputs and private GT")
    data.add_argument("--plan", required=True)
    data.add_argument("--source-root", required=True)
    data.add_argument("--settings", required=True)
    data.add_argument("--output", required=True)
    video_pack = sub.add_parser("video-backup-create", help="Store original media and metadata without changing decoded input bytes")
    for name in ("dataset", "source-root", "output"):
        video_pack.add_argument("--"+name, required=True)
    video_pack.add_argument("--deadline", type=float, required=True)
    video_pack.add_argument("--reserve-bytes", type=int, required=True)
    video_verify = sub.add_parser("video-backup-verify", help="Decode every original frame and verify exact PNG bytes on this device")
    for name in ("bundle", "receipt", "output"):
        video_verify.add_argument("--"+name, required=True)
    video_verify.add_argument("--deadline", type=float, required=True)
    video_verify.add_argument("--restore-to")
    video_verify.add_argument("--reserve-bytes", type=int, default=0)
    scorer = sub.add_parser("scorer-build", help="Freeze a standalone scorer in the current separate CPU scorer environment")
    scorer.add_argument("--references", required=True)
    scorer.add_argument("--settings", required=True)
    scorer.add_argument("--annotations", required=True)
    scorer.add_argument("--failure-policies", required=True)
    scorer.add_argument("--output", required=True)
    plan = sub.add_parser("prepare", help="Freeze a new explicit campaign and public input list")
    plan.add_argument("root")
    plan.add_argument("--config", required=True)
    plan.add_argument("--samples", required=True, help="JSON list of public sample manifest paths")
    plan.add_argument("--trials", help="Optional explicit sample_id/arm/repeat member list")
    plan.add_argument("--acceptance", help="Required formal acceptance receipt; never inferred from mock tests")
    demo = sub.add_parser("demo", help="Prepare and run all nine synthetic tasks, zero model requests")
    demo.add_argument("root")
    demo.add_argument("--prepare-only", action="store_true")
    for command in ("run", "resume", "status", "reconcile", "seal", "plan"):
        sub.add_parser(command).add_argument("root")
    backup = sub.add_parser("backup")
    backup.add_argument("root")
    backup.add_argument("destination")
    ev = sub.add_parser("evaluate", help="Independent evaluation of a fully sealed campaign")
    ev.add_argument("root")
    ev.add_argument("--output", required=True)
    ev.add_argument("--scorer-spec")
    ev.add_argument("--annotations")
    ev.add_argument("--expert", action="append", default=[], help="Imported same-input expert seal directory; repeat per expert bundle")
    report = sub.add_parser("report")
    report.add_argument("evaluation")
    report.add_argument("--output", required=True)
    export = sub.add_parser("expert-export", help="Prepare an immutable public-input worker bundle")
    export.add_argument("root")
    export.add_argument("--spec", required=True)
    export.add_argument("--output", required=True)
    ingest = sub.add_parser("expert-import", help="Verify and seal a complete returned worker bundle")
    ingest.add_argument("root")
    ingest.add_argument("--bundle", required=True)
    ingest.add_argument("--worker-results", required=True)
    ingest.add_argument("--output", required=True)
    worker = sub.add_parser("worker-once", help="Execute or replay one previously enabled expert request")
    worker.add_argument("bundle")
    worker.add_argument("root")
    worker.add_argument("request_id")
    return p


def sandbox_starts():
    import subprocess
    from code_vision.executor_linux import available
    if not available():
        return False
    return subprocess.run([shutil.which("bwrap") or "bwrap", "--unshare-all", "--ro-bind", "/", "/", "--", "/usr/bin/true"],
                          capture_output=True, timeout=10, check=False).returncode == 0


def dispatch(args):
    if args.command == 'fleet-prepare':
        from .fleet import prepare
        return prepare(args.root, load_json(args.plan))
    if args.command == 'fleet-status':
        from .fleet import status
        return status(args.root)
    if args.command == 'fleet-bind':
        from .fleet import bind_node
        return bind_node(args.root, args.node, args.suite)
    if args.command == "video-backup-create":
        from .video_archive import pack
        return pack(args.dataset, args.source_root, args.output,
                    deadline=args.deadline, reserve_bytes=args.reserve_bytes)
    if args.command == "video-backup-verify":
        from .common import write_json
        from .video_archive import verify
        result = verify(args.bundle, load_json(args.receipt), deadline=args.deadline,
                        restore_to=args.restore_to, reserve_bytes=args.reserve_bytes)
        write_json(args.output, result, immutable=True)
        return result
    if args.command == "source-audit":
        from .source_audit import audit
        result = audit(load_json(args.plan), args.output)
        return {k:v for k,v in result.items() if k not in {'samples','unresolved_duplicate_candidates'}} | {"needs_review":not result['passed'],"duplicate_candidates":len(result['unresolved_duplicate_candidates'])}
    if args.command == "analyze":
        from .analysis import analyze
        return analyze(load_json(args.plan), args.output)
    if args.command == "suite-prepare":
        from .suite import prepare_suite
        return prepare_suite(args.root, load_json(args.plan))
    if args.command == "suite-run":
        from .suite import run_suite
        return asyncio.run(run_suite(args.root))
    if args.command == "suite-status":
        from .suite import suite_status
        return suite_status(args.root)
    if args.command == "suite-report":
        from .suite import report_suite
        return report_suite(args.root)
    if args.command == "pipeline-prepare":
        from .pipeline import prepare_pipeline
        return prepare_pipeline(args.root, load_json(args.plan))
    if args.command == "pipeline-run":
        from .pipeline import run_pipeline
        return asyncio.run(run_pipeline(args.root))
    if args.command == "pipeline-status":
        from .pipeline import pipeline_status
        return pipeline_status(args.root)
    if args.command == "qualify":
        from .readiness import qualify_to_file
        return qualify_to_file(load_json(args.plan), args.output)
    if args.command == "qualify-combine":
        from .readiness import combine_qualifications
        return combine_qualifications(load_json(args.plan), args.output)
    if args.command == "settings-template":
        from .common import digest, write_json
        from .protocol_settings import settings_template
        document = settings_template(args.tasks.split(","))
        write_json(args.output, document, immutable=True)
        return {"settings_sha256": digest(document), "execution_enabled": False}
    if args.command in {"reference-fetch", "reference-check"}:
        from .references import fetch_references, verify_references
        function = fetch_references if args.command == "reference-fetch" else verify_references
        return function(args.root, args.tasks.split(","))
    if args.command == "data-prepare":
        from .protocol_data import prepare_dataset
        return prepare_dataset(args.plan, args.source_root, args.output, load_json(args.settings))
    if args.command == "scorer-build":
        from .protocol_scorer import build_scorer
        return build_scorer(args.output, args.references, load_json(args.settings), args.annotations, load_json(args.failure_policies))
    if args.command == "protocols":
        from .tasks import registry
        return {"contracts": registry(), "official_benchmarks_accepted": False}
    if args.command == "doctor":
        import os
        return {"environment": environment_identity(), "available_cpu_cores": len(os.sched_getaffinity(0)),
                "local_two_core_slots": len(os.sched_getaffinity(0)) // 2,
                "isolation_namespace_probe": sandbox_starts(),
                "paid_requests": 0, "gpu_operations": 0, "remote_workers_deployed": False}
    # The independent scorer/data environment deliberately excludes the Agent
    # runner and transaction kernel. Import them only for campaign operations.
    from .campaign import backup, controller_lock, open_campaign, prepare, seal
    if args.command == "prepare":
        locked = prepare(args.root, load_json(args.config), load_json(args.samples), load_json(args.trials) if args.trials else None,
                         acceptance_path=args.acceptance)
        return {"campaign": locked["campaign"], "trials": len(locked["trials"]), "execution_enabled": locked["config"]["execution_enabled"]}
    if args.command == "demo":
        from .fixtures import demo_config, make_samples
        from .runner import run_async
        root = Path(args.root).resolve()
        if root.exists():
            raise Invalid("Demo destination must be new; resume the existing campaign instead")
        if not args.prepare_only and not sandbox_starts():
            raise Invalid("The bubblewrap sandbox cannot start here, so no program of the agent would run. "
                          "See 'Install and test' in packages/agent-vision-bench/README.md")
        paths = make_samples(root / "data")
        locked = prepare(root / "campaign", demo_config(), paths)
        if args.prepare_only:
            return {"campaign": locked["campaign"], "campaign_path": str(root / "campaign"), "trials": len(locked["trials"]), "synthetic": True}
        status = asyncio.run(run_async(root / "campaign"))
        if status["needs_review"] or status["unresolved_requests"]:
            return status
        seal(root / "campaign")
        from .evaluation import evaluate, report
        result = evaluate(root / "campaign", root / "evaluation")
        report(root / "evaluation" / "evaluation.json", root / "report.md")
        return {"status": status, "valid_trials": result["valid_trials"], "planned_trials": result["planned_trials"],
                "synthetic": True, "official_benchmark_result": False, "report": str(root / "report.md")}
    if args.command in {"run", "resume"}:
        from .runner import run_async
        return asyncio.run(run_async(args.root))
    if args.command == "status":
        _, ledger, _ = open_campaign(args.root, validate_runtime=False, load_samples=False)
        return ledger.summary()
    if args.command == "plan":
        from .campaign import plan
        return plan(args.root)
    if args.command == "reconcile":
        from .provider import reconcile
        with controller_lock(args.root):
            _, ledger, _ = open_campaign(args.root)
            return {"recovery": reconcile(ledger), "status": ledger.summary()}
    if args.command == "seal":
        result = seal(args.root)
        return {"campaign": result["campaign"], "sealed_trials": result["planned_trials"]}
    if args.command == "backup":
        return backup(args.root, args.destination)
    if args.command == "evaluate":
        from .evaluation import evaluate
        result = evaluate(args.root, args.output, scorer_spec=args.scorer_spec, annotations=args.annotations, experts=args.expert)
        return {k: v for k, v in result.items() if k not in {"records", "scores"}}
    if args.command == "report":
        from .evaluation import report
        return report(args.evaluation, args.output)
    if args.command == "expert-export":
        from .worker import export_bundle
        return export_bundle(args.root, args.spec, args.output)
    if args.command == "worker-once":
        from .worker import worker_once
        return worker_once(args.bundle, args.root, args.request_id)
    if args.command == "expert-import":
        from .worker import import_results
        return import_results(args.root, args.bundle, args.worker_results, args.output)
    raise Invalid("Unsupported command")


def main():
    try:
        args = parser().parse_args()
        result = dispatch(args)
        print(canonical(result))
        if args.command == "demo" and result.get("valid_trials", 0) < result.get("planned_trials", 0):
            return 1
        if result.get("needs_review") or result.get("status", {}).get("needs_review"):
            return 3
        return 0
    except (Invalid, LimitReached, NeedsReview, FileNotFoundError) as error:
        print(canonical({"error": type(error).__name__, "message": str(error)}), file=sys.stderr)
        return 3 if isinstance(error, NeedsReview) else 2
