"""Finite end-to-end orchestration of already frozen campaigns.

There is no model configuration, cloud lifecycle API or implicit retry here.
The campaign and expert ledgers remain authoritative for paid execution.
Independent units can finish preparation/delivery while another is blocked;
allocation-wide accounting holds still prevent ALL new inference.
"""
from __future__ import annotations

from collections import Counter
import importlib.util
import os
from pathlib import Path
import time

from .campaign import controller_lock, open_campaign
from .common import (Invalid, LimitReached, NeedsReview, digest, file_hash,
                     identifier, load_artifact_json, load_json, source_revision, tree_manifest, write_json)
from .ledger import TERMINAL


def _binding(path):
    path = Path(path).absolute()
    if path.is_symlink() or not path.is_file():
        raise Invalid("Pipeline inputs must be existing regular files")
    return {"path": str(path), "sha256": file_hash(path)}


def _check_binding(binding):
    if _binding(binding["path"]) != binding:
        raise Invalid("Frozen pipeline input changed")
    return Path(binding["path"])


def enrollment_mode(plan):
    value = plan.get('budget_enrollment', 'whole_suite')
    if value not in ('whole_suite', 'sequential_units'):
        raise Invalid('Budget enrollment must be whole_suite or sequential_units')
    return value


def _allocation_handle(locked):
    if locked['config']['mode'] == 'synthetic':
        return None
    variable = locked['config'].get('authorization', {}).get('allocation_root_env')
    value = os.environ.get(variable, '') if variable else ''
    if not value or not Path(value).is_absolute():
        raise Invalid('Sequential units require an absolute allocation deployment handle')
    return value


def prepare_pipeline(root, plan):
    """Freeze the complete denominator and stage graph, without executing it."""
    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise Invalid("Pipeline destination must be new; resume its original plan")
    if plan.get("schema") != "avb.pipeline-plan.v1":
        raise Invalid("Explicit pipeline plan required")
    identifier(plan.get("name"), "pipeline name")
    if type(plan.get("execution_enabled")) is not bool:
        raise Invalid("Explicit pipeline execution gate required")
    deadline = plan.get("deadline_epoch")
    if type(deadline) not in (int, float) or not 0 < deadline < float("inf"):
        raise Invalid("Finite absolute pipeline deadline required")
    sequential = enrollment_mode(plan) == 'sequential_units'
    units = plan.get("units")
    if not isinstance(units, list) or not units:
        raise Invalid("Explicit nonempty pipeline units required")
    stages, bindings, outputs, seen_campaigns, seen_units = [], {}, [], set(), set()
    original_roots = []
    native_formal = False

    def bind(path):
        row = _binding(path)
        bindings[row["path"]] = row
        return row["path"]

    def output(path):
        path = Path(path).absolute()
        if path.exists() or path.is_symlink():
            raise Invalid("Pipeline output must be new at preparation")
        outputs.append(path)
        return str(path)

    def stage(unit, name, kind, dependencies, **arguments):
        key = unit + "." + name
        stages.append({"id": key, "unit": unit, "kind": kind,
                       "depends_on": dependencies, "arguments": arguments})
        return key

    predecessor = None
    for unit in units:
        unit_id = identifier(unit.get("id"), "pipeline unit")
        if unit_id in seen_units:
            raise Invalid("Duplicate pipeline unit")
        seen_units.add(unit_id)
        campaign = Path(unit["campaign"]).resolve()
        locked, _, _ = open_campaign(campaign, load_samples=False)
        native_unit = locked['config']['mode'] == 'formal' and locked['config'].get('native_codex_workspace') is True
        global_release = None
        if native_unit:
            native_formal = True
            if sequential:
                raise Invalid('Native global prediction barrier requires whole-suite allocation')
            value = plan.get('global_prediction_release')
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise Invalid('Native formal pipeline requires a fixed absolute global release path')
            global_release = str(Path(value).resolve())
            if Path(global_release).exists() or Path(global_release).is_symlink():
                raise Invalid('Global prediction release must not precede pipeline preparation')
        if locked["campaign"] in seen_campaigns:
            raise Invalid("A campaign may appear only once in a pipeline")
        seen_campaigns.add(locked["campaign"])
        bind(campaign / "locked.json")
        bind(campaign / "preparation.json")
        if deadline > locked["config"]["deadline_epoch"]:
            raise Invalid("Pipeline cannot extend a campaign's experiment window")
        admission = []
        if sequential:
            admitted = stage(unit_id, 'allocation-enroll', 'allocation_enroll',
                             [predecessor] if predecessor else [], campaign=str(campaign))
            admission = [admitted]
        agent = stage(unit_id, "agent", "agent", admission, campaign=str(campaign))
        seal = stage(unit_id, "seal", "seal", [agent], campaign=str(campaign))
        expert_stages, imported_paths = [], []
        for index, expert in enumerate(unit.get("experts", [])):
            placement = expert.get("placement")
            if placement not in {"local", "collect_only", "reuse"}:
                raise Invalid("Explicit local, collect_only or reuse expert placement required")
            spec_path = bind(expert["spec"])
            from .worker import validate_spec
            spec = validate_spec(load_json(spec_path))
            if placement != "reuse" and deadline > spec.get("deadline_epoch", deadline):
                raise Invalid("Pipeline cannot extend an expert's experiment window")
            if placement == "reuse":
                # Reuse is an evidence transfer, not a renewed inference permit.
                # The original campaign/runtime is never opened for execution.
                original_campaign = Path(expert["original_campaign"]).resolve()
                original_results = Path(expert["original_results"]).resolve()
                original_roots.extend([original_campaign, original_results])
                from .evaluation import verified_seal
                verified_seal(original_campaign)
                for name in ("locked.json", "prediction-seal.json"):
                    bind(original_campaign / name)
                old_seal = load_json(bind(original_results / "expert-seal.json"))
                if (old_seal["expert_identity_sha256"] != digest(spec["identity"])
                        or any(m["definition"]["arm"] != spec.get("arm", "E1") for m in old_seal["members"])):
                    raise Invalid("Reused expert differs from the planned identity or comparison arm")
                imported = output(expert["imported"])
                reused = stage(unit_id, f"expert-{index}-reuse", "expert_reuse", [seal],
                               campaign=str(campaign), original_campaign=str(original_campaign),
                               original_results=str(original_results), output=imported)
                expert_stages.append(reused)
                imported_paths.append(imported)
                continue
            if placement == "local" and spec["kind"] != "fixture":
                # A pipeline cannot silently turn the CPU control host into a
                # GPU worker. Deployment must explicitly name this node and
                # its shared cross-pipeline lock before local execution.
                identifier(expert.get("node_id"), "expert node")
                if not expert.get("node_id_env") or not expert.get("node_state_root_env"):
                    raise Invalid("Real local experts require deployment node identity and shared state handles")
                node_guard = bind(expert["node_guard"])
            else:
                node_guard = None
            bundle = output(expert["bundle"])
            results = output(expert["results"])
            imported = output(expert["imported"])
            export = stage(unit_id, f"expert-{index}-export", "expert_export", admission,
                           campaign=str(campaign), spec=spec_path, output=bundle)
            run = stage(unit_id, f"expert-{index}-run", "expert_run", [export],
                        campaign=str(campaign), bundle=bundle, results=results,
                        placement=placement, node_id=expert.get("node_id"),
                        node_id_env=expert.get("node_id_env"),
                        node_state_root_env=expert.get("node_state_root_env"), node_guard=node_guard)
            ingest = stage(unit_id, f"expert-{index}-import", "expert_import", [run, seal],
                           campaign=str(campaign), bundle=bundle, results=results, output=imported)
            expert_stages.append(ingest)
            imported_paths.append(imported)
        evaluation = output(unit["evaluation"])
        scorer = bind(unit["scorer_spec"]) if unit.get("scorer_spec") else None
        annotations = bind(unit["annotations"]) if unit.get("annotations") else None
        if locked["config"]["mode"] != "synthetic" and (not scorer or not annotations or not expert_stages):
            raise Invalid("Real end-to-end pipelines require the frozen scorer, annotations and experts")
        evaluate = stage(unit_id, "evaluate", "evaluate", [seal, *expert_stages],
                         campaign=str(campaign), output=evaluation, scorer_spec=scorer,
                         annotations=annotations, experts=imported_paths, global_release=global_release)
        report = stage(unit_id, "report", "report", [evaluate],
                       evaluation=str(Path(evaluation) / "evaluation.json"), output=output(unit["report"]))
        delivered = report
        if unit.get("backup"):
            delivered = stage(unit_id, "backup", "backup", [report],
                              campaign=str(campaign), output=output(unit["backup"]))
        if sequential:
            predecessor = stage(unit_id, 'allocation-settle', 'allocation_settle', [delivered],
                                campaign=str(campaign))
    # Cross-unit output collisions must be detected before any model call.
    campaigns = [Path(u["campaign"]).resolve() for u in units]
    if native_formal:
        release = Path(plan['global_prediction_release']).resolve()
        if any(release == p or p in release.parents for p in [*campaigns, *outputs]):
            raise Invalid('Global release must remain outside Agent, expert and evaluation outputs')
    if len(set(outputs)) != len(outputs):
        raise Invalid("Pipeline stages share an output destination")
    for destination in outputs:
        for other in [root, *campaigns, *original_roots, *outputs]:
            if destination == other:
                continue
            if destination in other.parents or other in destination.parents:
                raise Invalid("Pipeline state, campaigns and stage outputs must not overlap")
        if any(destination == x for x in [*campaigns, *original_roots]) or destination == root:
            raise Invalid("Pipeline output overlaps its controller or campaign")
    frozen = {"schema": "avb.pipeline.v1", "name": plan["name"],
              "execution_enabled": plan["execution_enabled"], "deadline_epoch": deadline,
              "source_revision": source_revision(), "inputs": bindings, "stages": stages,
              "campaigns": sorted(seen_campaigns), "automatic_paid_retry": False,
              "cloud_lifecycle_actions": False}
    if 'budget_enrollment' in plan:
        frozen['budget_enrollment'] = plan['budget_enrollment']
    if native_formal:
        frozen['native_formal'] = True
        frozen['global_prediction_release'] = str(Path(plan['global_prediction_release']).resolve())
    write_json(root / "pipeline.json", frozen, immutable=True)
    write_json(root / "identity.json", {"pipeline_sha256": digest(frozen)}, immutable=True)
    return {"pipeline_sha256": digest(frozen), "units": len(units), "stages": len(stages),
            "execution_enabled": plan["execution_enabled"], "model_requests": 0}


def _open(root):
    root = Path(root).resolve()
    frozen = load_json(root / "pipeline.json")
    if digest(frozen) != load_json(root / "identity.json")["pipeline_sha256"]:
        raise Invalid("Frozen pipeline identity changed")
    if frozen["source_revision"] != source_revision():
        raise Invalid("Pipeline runtime changed; use the frozen checkout")
    for binding in frozen["inputs"].values():
        _check_binding(binding)
    return root, frozen


def _tree(path, manifest_name):
    path = Path(path)
    if not (path / manifest_name).is_file():
        raise NeedsReview("Partial stage output retained; recover its original receipt before continuing")
    return tree_manifest(path)


def _evidence(stage):
    """Hash immutable stage products, never a live SQLite database."""
    args, kind = stage["arguments"], stage["kind"]
    if kind in {'allocation_enroll', 'allocation_settle'}:
        locked, _, _ = open_campaign(args['campaign'], load_samples=False)
        allocation = _allocation_handle(locked)
        if allocation is None:
            result = {'synthetic': True, 'campaign': locked['campaign'], 'kind': kind}
            if kind == 'allocation_settle':
                from .evaluation import verified_seal
                _, sealed = verified_seal(args['campaign'])
                result['prediction_seal_sha256'] = digest(sealed)
            return result
        from .allocation import enrollment_evidence, settlement_evidence
        verifier = enrollment_evidence if kind == 'allocation_enroll' else settlement_evidence
        return verifier(allocation, args['campaign'])
    if kind == "agent":
        _, ledger, _ = open_campaign(args["campaign"], load_samples=False)
        summary = ledger.summary()
        if summary["needs_review"] or summary["unresolved_requests"]:
            raise NeedsReview("Campaign still has unresolved accounting")
        if any(r["state"] not in TERMINAL for r in ledger.store.jobs(ledger.campaign)):
            raise NeedsReview("Campaign has not reached its complete planned denominator")
        return {"summary": summary, "trials": tree_manifest(Path(args["campaign"]) / "trials")}
    if kind == "seal":
        from .evaluation import verified_seal
        _, sealed = verified_seal(args["campaign"])
        return {"prediction_seal_sha256": digest(sealed)}
    if kind == "expert_run":
        from .worker import verify_worker_results
        return verify_worker_results(args["bundle"], args["results"])
    if kind == "report":
        from .evaluation import report
        if not Path(args["output"]).is_file():
            raise Invalid("Completed report is missing")
        report(args["evaluation"], args["output"])
        return {"report_sha256": file_hash(args["output"])}
    names = {"expert_export": "bundle.json", "expert_import": "expert-seal.json", "expert_reuse": "expert-seal.json",
             "evaluate": "evaluation.json", "backup": "backup-manifest.json"}
    result = _tree(args["output"], names[kind])
    locked = load_json(Path(args["campaign"]) / "locked.json")
    if kind == "expert_export":
        from .allocation import expert_bundle_identity
        identity, spec = expert_bundle_identity(args["output"])
        header = load_json(Path(args["output"]) / "bundle.json")
        if (identity["campaign"] != locked["campaign"] or spec != load_json(args["spec"])
                or {k: v for k, v in result.items() if k != "bundle.json"} != header["files"]):
            raise Invalid("Recovered expert bundle does not match its frozen stage")
    if kind in {"expert_import", "expert_reuse"}:
        from .evaluation import combined_members, verified_seal
        checked_locked, sealed = verified_seal(args["campaign"])
        combined_members(Path(args["campaign"]), checked_locked, sealed, [args["output"]], require_complete=False)
        imported = load_json(Path(args["output"]) / "expert-seal.json")
        if kind == "expert_import" and imported["bundle_sha256"] != file_hash(Path(args["bundle"]) / "bundle.json"):
            raise Invalid("Recovered expert import belongs to another bundle")
        if kind == "expert_reuse":
            original_locked, original_seal = verified_seal(args["original_campaign"])
            original_root = Path(args["original_results"])
            originals = combined_members(Path(args["original_campaign"]), original_locked, original_seal,
                                         [original_root], require_complete=False)
            by_job = {m["job"]: m for m, location in originals if location == original_root}
            if (imported.get("reuse_source_campaign") != original_locked["campaign"]
                    or imported.get("new_gpu_forwards") != 0):
                raise Invalid("Recovered expert reuse provenance changed")
            for member in imported["members"]:
                reuse = load_json(Path(args["output"]) / "trials" / member["job"] / "reuse-evidence.json")
                original = by_job.get(reuse["original_job"])
                if (original is None or member["definition"] != original["definition"]
                        or member["state"] != original["state"]
                        or member["worker_receipt_sha256"] != original["worker_receipt_sha256"]
                        or reuse["original_campaign"] != original_locked["campaign"]
                        or reuse["original_expert_seal_sha256"] != file_hash(original_root / "expert-seal.json")
                        or reuse["original_submission"] != original["submission"]
                        or (member["state"] == "completed"
                            and member["submission"]["files"] != original["submission"]["files"])):
                    raise Invalid("Reused expert output no longer matches the exact original evidence")
    if kind == "evaluate":
        from .evaluation import combined_members, validate_scores, verified_seal
        checked_locked, sealed = verified_seal(args["campaign"])
        members = combined_members(Path(args["campaign"]), checked_locked, sealed, args["experts"])
        evaluated = load_json(Path(args["output"]) / "evaluation.json")
        if (evaluated["campaign"] != locked["campaign"] or evaluated["planned_trials"] != len(members)
                or evaluated["prediction_seal_sha256"] != file_hash(Path(args["campaign"]) / "prediction-seal.json")
                or evaluated["synthetic"] != (locked["config"]["mode"] == "synthetic")):
            raise Invalid("Recovered evaluation does not cover the frozen comparison")
        if evaluated["schema"] == "avb.evaluation.v1":
            request = load_json(Path(args["output"]) / "request.json")
            scores = load_json(Path(args["output"]) / "scores.json")
            receipt = load_json(Path(args["output"]) / "scorer-receipt.json")
            if (evaluated["contract_sha256"] != locked["config"]["evaluation_contract_sha256"]
                    or evaluated["scores_sha256"] != file_hash(Path(args["output"]) / "scores.json")
                    or evaluated["scores"] != scores or receipt["returncode"] != 0
                    or receipt["request_sha256"] != file_hash(Path(args["output"]) / "request.json")):
                raise Invalid("Recovered scorer result changed")
            validate_scores(scores, request)
        elif (evaluated["schema"] != "avb.engineering-evaluation.v1" or not evaluated["synthetic"]
              or {r["job"] for r in evaluated["records"]} != {m["job"] for m, _ in members}):
            raise Invalid("Recovered evaluation omitted or replaced planned members")
    if kind == "backup":
        manifest = load_artifact_json(Path(args["output"]) / "backup-manifest.json")
        if {k: v for k, v in result.items() if k != "backup-manifest.json"} != manifest["files"]:
            raise Invalid("Backup bytes differ from their frozen manifest")
        if load_json(Path(args["output"]) / "locked.json") != locked:
            raise Invalid("Recovered backup belongs to another campaign")
    return {"files": result}


def _artifact_exists(stage):
    args, kind = stage["arguments"], stage["kind"]
    if kind in {"agent", "expert_run", "allocation_enroll", "allocation_settle"}:
        return False  # Their ledgers perform original-receipt recovery.
    if kind == "seal":
        return (Path(args["campaign"]) / "prediction-seal.json").exists()
    return Path(args["output"]).exists()


async def _execute(stage, pipeline_root):
    args, kind = stage["arguments"], stage["kind"]
    # A completed artifact may precede the pipeline receipt when a controller
    # dies. Validate and adopt it, without overwriting or repeating its action.
    if _artifact_exists(stage):
        return _evidence(stage)
    if kind in {'allocation_enroll', 'allocation_settle'}:
        locked, _, _ = open_campaign(args['campaign'], load_samples=False)
        allocation = _allocation_handle(locked)
        if allocation is not None:
            from .allocation import check_execution_holds, enroll, enrollment_evidence, settle
            if kind == 'allocation_enroll':
                try:
                    return enrollment_evidence(allocation, args['campaign'])
                except NeedsReview:
                    pass
                check_execution_holds(allocation)
                enroll(allocation, args['campaign'])
            else:
                settle(allocation, args['campaign'])
    elif kind == "agent":
        # Finished original jobs remain deliverable when another campaign
        # has paused new inference, or the controller lost its stage receipt.
        try:
            return _evidence(stage)
        except NeedsReview:
            pass
        from .runner import run_async
        await run_async(args["campaign"])
    elif kind == "seal":
        from .campaign import seal
        seal(args["campaign"])
    elif kind == "expert_export":
        from .worker import export_bundle
        export_bundle(args["campaign"], args["spec"], args["output"])
    elif kind == "expert_run":
        from .worker import verify_worker_results, worker_once
        bundle = load_json(Path(args["bundle"]) / "bundle.json")
        spec = load_json(Path(args["bundle"]) / "worker-spec.json")
        if args["placement"] == "collect_only":
            return verify_worker_results(args["bundle"], args["results"])
        locked, _, _ = open_campaign(args["campaign"], load_samples=False)
        if locked["config"].get("authorization", {}).get("allocation_root_env"):
            from .allocation import check_execution_holds, enroll_expert_bundle
            variable = locked["config"]["authorization"]["allocation_root_env"]
            if not os.environ.get(variable):
                raise Invalid("Allocation deployment handle unavailable")
            # The campaign's allocation is authoritative even when an older
            # expert spec omitted its own allocation handle. Finished work is
            # still collectible; new execution must obey the shared hold.
            if Path(args['results']).exists():
                try:
                    return verify_worker_results(args['bundle'], args['results'])
                except NeedsReview:
                    pass
            check_execution_holds(os.environ[variable])
            enroll_expert_bundle(os.environ[variable], args["bundle"])
        if spec["kind"] == "fixture":
            for request in bundle["requests"]:
                worker_once(args["bundle"], args["results"], request)
        else:
            if os.environ.get(args["node_id_env"]) != args["node_id"]:
                raise Invalid("This controller is not the explicitly assigned expert node")
            state_root = os.environ.get(args["node_state_root_env"])
            if not state_root or not Path(state_root).is_absolute():
                raise Invalid("Shared expert node lock is unavailable")
            # Use exactly the same durable node guard as remote dispatch. It
            # blocks across bundles after a lost execution, not only per spool.
            module_spec = importlib.util.spec_from_file_location("avb_pipeline_node_guard", args["node_guard"])
            guard = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(guard)
            assignments = guard.assignments(pipeline_root / "assignments", args["bundle"], [args["node_id"]])
            for request in bundle["requests"]:
                guard.run_assigned(state_root, args["node_id"], assignments, args["bundle"],
                                   args["results"], request,
                                   expected_assignment_sha256=digest(load_json(assignments)))
    elif kind == "expert_import":
        from .worker import import_results
        import_results(args["campaign"], args["bundle"], args["results"], args["output"])
    elif kind == "expert_reuse":
        from .worker import reuse_results
        reuse_results(args["campaign"], args["original_campaign"], args["original_results"], args["output"])
    elif kind == "evaluate":
        from .evaluation import evaluate
        evaluate(args["campaign"], args["output"], scorer_spec=args["scorer_spec"],
                 annotations=args["annotations"], experts=args["experts"],
                 global_release=args.get('global_release'))
    elif kind == "report":
        from .evaluation import report
        report(args["evaluation"], args["output"])
    elif kind == "backup":
        from .campaign import backup
        backup(args["campaign"], args["output"])
    else:
        raise Invalid("Unknown pipeline stage")
    return _evidence(stage)


async def run_pipeline(root, *, phase='all'):
    root, frozen = _open(root)
    if not frozen["execution_enabled"]:
        raise Invalid("Pipeline is disabled")
    if phase not in {'all', 'predict', 'deliver'}:
        raise Invalid('Pipeline phase must be all, predict or deliver')
    if frozen.get('native_formal') and phase == 'all':
        raise Invalid('Native formal execution requires separate prediction and delivery phases')
    delivery_kinds = {'evaluate', 'report', 'backup', 'allocation_settle'}
    with controller_lock(root):
        rows, completed = [], set()
        for stage in frozen["stages"]:
            directory = root / "stages" / stage["id"]
            receipt_path = directory / "receipt.json"
            row = {"id": stage["id"], "unit": stage["unit"], "kind": stage["kind"]}
            if phase == 'predict' and stage['kind'] in delivery_kinds:
                rows.append({**row, 'state': 'waiting_delivery_phase'})
                continue
            if any(d not in completed for d in stage["depends_on"]):
                rows.append({**row, "state": "waiting_dependencies"})
                continue
            try:
                if receipt_path.exists():
                    receipt = load_artifact_json(receipt_path)
                    if receipt["stage_sha256"] != digest(stage) or receipt["evidence"] != _evidence(stage):
                        raise Invalid("Completed pipeline stage changed")
                    replayed = True
                else:
                    write_json(root / "status.json", {"schema": "avb.pipeline-status.v1",
                               "pipeline_sha256": digest(frozen), "state": "running",
                               "current_stage": stage["id"], "completed_stages": len(completed),
                               "planned_stages": len(frozen["stages"]), "stages": rows})
                    # Delivery of already finished work remains possible after
                    # the experiment window, but never new inference.
                    if ((phase == 'deliver' and stage['kind'] not in delivery_kinds)
                            or (time.time() >= frozen["deadline_epoch"] and stage["kind"] in {"agent", "expert_run"})):
                        evidence = _evidence(stage)
                    else:
                        if not (directory / "intent.json").exists():
                            write_json(directory / "intent.json", {"stage_sha256": digest(stage),
                                       "started_epoch": time.time()}, immutable=True)
                        elif load_json(directory / "intent.json")["stage_sha256"] != digest(stage):
                            raise Invalid("Pipeline stage intent changed")
                        evidence = await _execute(stage, root)
                    write_json(receipt_path, {"schema": "avb.pipeline-stage.v1", "stage_sha256": digest(stage),
                               "evidence": evidence}, immutable=True)
                    replayed = False
                completed.add(stage["id"])
                rows.append({**row, "state": "completed", "replayed": replayed})
            except (Invalid, LimitReached, NeedsReview, OSError) as error:
                # Never log provider payloads, exception strings or credentials.
                # Each underlying ledger retains the precise private evidence.
                event = {**row, "state": "needs_review", "error_type": type(error).__name__}
                write_json(directory / "events" / (str(time.time_ns()) + ".json"), event, immutable=True)
                rows.append(event)
        result = {"schema": "avb.pipeline-status.v1", "pipeline_sha256": digest(frozen),
                  "planned_stages": len(frozen["stages"]), "completed_stages": len(completed),
                  "states": dict(Counter(r["state"] for r in rows)), "stages": rows,
                  "needs_review": any(r['state'] not in {'completed', 'waiting_delivery_phase'} for r in rows),
                  "cloud_lifecycle_actions": 0}
        if phase != 'all':
            result['phase'] = phase
        write_json(root / "status.json", result)
        return result


def pipeline_status(root):
    root, frozen = _open(root)
    if (root / "status.json").exists():
        return load_json(root / "status.json")
    return {"pipeline_sha256": digest(frozen), "planned_stages": len(frozen["stages"]),
            "completed_stages": 0, "state": "prepared", "execution_enabled": frozen["execution_enabled"]}
