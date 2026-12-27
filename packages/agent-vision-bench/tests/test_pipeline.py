"""Real process/ledger pipeline tests. Providers and experts are synthetic."""
import asyncio
import copy
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from agent_video_bench.campaign import open_campaign, prepare
from agent_video_bench.common import Invalid, NeedsReview, digest, load_json, write_json
from agent_video_bench.fixtures import demo_config, make_samples
from agent_video_bench.pipeline import prepare_pipeline, run_pipeline


class PipelineTests(unittest.TestCase):
    def test_campaign_hold_blocks_expert_when_legacy_spec_omits_allocation(self):
        from agent_video_bench import pipeline as module
        from agent_video_bench.allocation import hold
        from agent_video_bench.worker import export_bundle
        unit = self.unit()
        expert = unit['experts'][0]
        export_bundle(unit['campaign'], expert['spec'], expert['bundle'])
        allocation = self.root / 'allocation'
        write_json(allocation / 'registry.json', {'campaigns': {}})
        hold(allocation, 'Unresolved original model reply', {'campaign': 'test'})
        locked, ledger, samples = open_campaign(unit['campaign'])
        locked['config']['authorization'] = {'allocation_root_env': 'AVB_TEST_ALLOCATION'}
        stage = {'kind': 'expert_run', 'arguments': {'campaign': unit['campaign'],
            'bundle': expert['bundle'], 'results': expert['results'], 'placement': 'local'}}
        with patch.dict(os.environ, {'AVB_TEST_ALLOCATION': str(allocation)}), \
                patch.object(module, 'open_campaign', return_value=(locked, ledger, samples)), \
                patch('agent_video_bench.worker.worker_once', side_effect=AssertionError('No forward under shared hold')):
            with self.assertRaises(NeedsReview):
                asyncio.run(module._execute(stage, self.root / 'pipeline'))
        self.assertFalse(Path(expert['results']).exists())

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def unit(self, name="first", tasks=None, placement="local"):
        root = self.root / name
        campaign = root / "campaign"
        prepare(campaign, demo_config(), make_samples(root / "data", tasks or ["V04"]))
        spec = {"schema": "avb.expert-worker.v1", "kind": "fixture", "execution_enabled": True,
                "identity": {k: "synthetic-" + k for k in
                             ("model_id", "source_commit", "environment_sha256", "weights_sha256", "protocol_acceptance_sha256")},
                "max_jobs": 9, "job_timeout_seconds": 10}
        write_json(root / "worker.json", spec)
        return {"id": name, "campaign": str(campaign), "experts": [{"spec": str(root / "worker.json"),
                "bundle": str(root / "bundle"), "results": str(root / "worker-results"),
                "imported": str(root / "expert-imported"), "placement": placement}],
                "evaluation": str(root / "evaluation"), "report": str(root / "report.md"),
                "backup": str(root / "backup")}

    def plan(self, units, **extra):
        value = {"schema": "avb.pipeline-plan.v1", "name": "synthetic-pipeline", "execution_enabled": True,
                 "deadline_epoch": time.time() + 300, "units": units, **extra}
        prepare_pipeline(self.root / "pipeline", value)
        return self.root / "pipeline"

    def test_all_nine_agent_expert_score_report_backup_and_replay(self):
        unit = self.unit(tasks=[f"V{i:02d}" for i in range(1, 10)])
        pipeline = self.plan([unit])
        first = asyncio.run(run_pipeline(pipeline))
        self.assertFalse(first["needs_review"])
        self.assertEqual(first["completed_stages"], 8)
        evaluated = load_json(Path(unit["evaluation"]) / "evaluation.json")
        self.assertEqual(evaluated["planned_trials"], 27)
        self.assertTrue(evaluated["synthetic"])
        self.assertFalse(evaluated["official_benchmark_result"])
        _, ledger, _ = open_campaign(unit["campaign"])
        usage = ledger.summary()["usage"]
        with patch("agent_video_bench.runner.run_async", side_effect=AssertionError("No second agent run")), \
                patch("agent_video_bench.worker.worker_once", side_effect=AssertionError("No second expert run")):
            second = asyncio.run(run_pipeline(pipeline))
        self.assertFalse(second["needs_review"])
        self.assertTrue(all(x["replayed"] for x in second["stages"]))
        self.assertEqual(ledger.summary()["usage"], usage)
        self.assertEqual(usage["usd_micros"], 0)
        from agent_video_bench.readiness import qualify
        qualification = qualify({'schema': 'avb.qualification-plan.v1', 'pipelines': [str(pipeline)],
                                 'expected_model': 'us.openai.gpt-6.3-astra',
                                 'protocols': {f'V{i:02d}': {'minimum_complete_frames': 3, 'minimum_paired_inputs': 1}
                                               for i in range(1, 10)}})
        self.assertFalse(qualification['real_development_qualified'])
        self.assertFalse(qualification['formal_execution_enabled'])
        self.assertEqual(qualification['allocation_holds_released'], 0)
        self.assertTrue(all(t['evidence_inputs'] == 1 and t['real_paired_inputs'] == 0
                            for t in qualification['protocols'].values()))

    def test_crash_after_evaluation_recovers_artifact_without_rescoring(self):
        unit = self.unit()
        pipeline = self.plan([unit])
        from agent_video_bench import pipeline as module
        original = module.write_json
        def crash(path, value, **kwargs):
            if str(path).endswith("first.evaluate/receipt.json"):
                raise SystemExit("injected controller exit after durable evaluation")
            return original(path, value, **kwargs)
        with patch.object(module, "write_json", side_effect=crash), self.assertRaises(SystemExit):
            asyncio.run(run_pipeline(pipeline))
        self.assertTrue((Path(unit["evaluation"]) / "evaluation.json").exists())
        with patch("agent_video_bench.evaluation.evaluate", side_effect=AssertionError("No duplicate scoring")):
            result = asyncio.run(run_pipeline(pipeline))
        self.assertFalse(result["needs_review"])

    def test_finished_agent_is_delivered_without_reentering_inference(self):
        unit = self.unit(tasks=['V08'])
        root = self.plan([unit])
        from agent_video_bench import pipeline as module
        original = module.write_json
        def crash(path, value, **kwargs):
            if str(path).endswith('first.agent/receipt.json'):
                raise SystemExit('Controller stopped after original jobs became terminal')
            return original(path, value, **kwargs)
        with patch.object(module, 'write_json', side_effect=crash), self.assertRaises(SystemExit):
            asyncio.run(run_pipeline(root))
        _, ledger, _ = open_campaign(unit['campaign'])
        usage = ledger.summary()['usage']
        with patch('agent_video_bench.runner.run_async',
                   side_effect=AssertionError('Delivery must not enter the inference admission gate')):
            result = asyncio.run(run_pipeline(root))
        self.assertFalse(result['needs_review'])
        self.assertEqual(ledger.summary()['usage'], usage)

    def test_original_expert_reuse_never_dispatches_or_mutates_original(self):
        from agent_video_bench.common import file_hash, tree_manifest
        first = self.unit()
        self.assertFalse(asyncio.run(run_pipeline(self.plan([first])))["needs_review"])
        original_results = Path(first["experts"][0]["imported"])
        original_files = tree_manifest(original_results)
        original_seal = file_hash(Path(first["campaign"]) / "prediction-seal.json")
        root = self.root / "repaired"
        samples = [r["path"] for r in load_json(Path(first["campaign"]) / "locked.json")["samples"]]
        prepare(root / "campaign", demo_config(name="reuse-check"), samples)
        unit = {"id": "reused", "campaign": str(root / "campaign"),
                "experts": [{"spec": first["experts"][0]["spec"], "placement": "reuse",
                             "original_campaign": first["campaign"], "original_results": str(original_results),
                             "imported": str(root / "experts")}],
                "evaluation": str(root / "evaluation"), "report": str(root / "report.md")}
        pipeline = root / "controller"
        prepare_pipeline(pipeline, {"schema": "avb.pipeline-plan.v1", "name": "reuse-only", "execution_enabled": True,
                                    "deadline_epoch": time.time() + 300, "units": [unit]})
        with patch("agent_video_bench.worker.worker_once", side_effect=AssertionError("Expert must be reused")):
            result = asyncio.run(run_pipeline(pipeline))
            replay = asyncio.run(run_pipeline(pipeline))
        self.assertFalse(result["needs_review"])
        self.assertFalse(replay["needs_review"])
        self.assertEqual(load_json(root / "experts/expert-seal.json")["new_gpu_forwards"], 0)
        self.assertEqual(load_json(root / "evaluation/evaluation.json")["planned_trials"], 3)
        self.assertEqual(tree_manifest(original_results), original_files)
        self.assertEqual(file_hash(Path(first["campaign"]) / "prediction-seal.json"), original_seal)
        predicted = next((original_results / "trials").glob("*/submission/prediction.json"))
        write_json(predicted, {"tampered": True})
        checked = asyncio.run(run_pipeline(pipeline))
        self.assertTrue(checked["needs_review"])
        row = next(s for s in checked["stages"] if s["kind"] == "expert_reuse")
        self.assertEqual(row["state"], "needs_review")

    def test_unavailable_expert_does_not_erase_unit_or_block_independent_delivery(self):
        blocked = self.unit("blocked", placement="collect_only")
        ready = self.unit("ready", tasks=["V08"])
        pipeline = self.plan([blocked, ready])
        status = asyncio.run(run_pipeline(pipeline))
        self.assertTrue(status["needs_review"])
        self.assertTrue(all(s["state"] == "completed" for s in status["stages"] if s["unit"] == "ready"))
        self.assertEqual(len(status["stages"]), 16)
        self.assertFalse(Path(blocked["evaluation"]).exists())
        self.assertTrue(Path(ready["report"]).exists())

    def test_disabled_and_changed_plan_never_dispatch(self):
        unit = self.unit()
        pipeline = self.plan([unit], execution_enabled=False)
        with patch("agent_video_bench.runner.run_async", side_effect=AssertionError("Not authorized")):
            with self.assertRaisesRegex(Invalid, "disabled"):
                asyncio.run(run_pipeline(pipeline))
            changed = load_json(pipeline / "pipeline.json")
            changed["execution_enabled"] = True
            write_json(pipeline / "pipeline.json", changed)
            with self.assertRaisesRegex(Invalid, "identity changed"):
                asyncio.run(run_pipeline(pipeline))

    def test_partial_export_is_preserved_without_repeat_or_inference(self):
        unit = self.unit()
        pipeline = self.plan([unit])
        partial = Path(unit["experts"][0]["bundle"])
        write_json(partial / "unfinished.json", {"partial": True})
        with patch("agent_video_bench.worker.export_bundle", side_effect=AssertionError("Never overwrite")), \
                patch("agent_video_bench.worker.worker_once", side_effect=AssertionError("Never dispatch")):
            status = asyncio.run(run_pipeline(pipeline))
        self.assertTrue(status["needs_review"])
        self.assertEqual(load_json(partial / "unfinished.json"), {"partial": True})
        self.assertFalse(Path(unit["evaluation"]).exists())

    def test_tampered_expert_output_prevents_replay_and_scoring(self):
        unit = self.unit()
        pipeline = self.plan([unit])
        self.assertFalse(asyncio.run(run_pipeline(pipeline))["needs_review"])
        predicted = next(Path(unit["experts"][0]["results"]).glob("*/prediction/prediction.json"))
        write_json(predicted, {"tampered": True})
        status = asyncio.run(run_pipeline(pipeline))
        row = next(s for s in status["stages"] if s["id"] == "first.expert-0-run")
        self.assertEqual(row["state"], "needs_review")
        self.assertEqual(next(s for s in status["stages"] if s["id"] == "first.evaluate")["state"], "waiting_dependencies")

    def test_expired_pipeline_does_not_start_agent_or_expert(self):
        unit = self.unit()
        pipeline = self.plan([unit], deadline_epoch=time.time() - 1)
        with patch("agent_video_bench.runner.run_async", side_effect=AssertionError("Expired")), \
                patch("agent_video_bench.worker.worker_once", side_effect=AssertionError("Expired")):
            status = asyncio.run(run_pipeline(pipeline))
        self.assertTrue(status["needs_review"])
        self.assertFalse(Path(unit["evaluation"]).exists())
        _, ledger, _ = open_campaign(unit["campaign"])
        self.assertEqual(ledger.summary()["usage"]["agent_calls"], 0)

    def test_overlap_and_duplicate_campaign_rejected_before_execution(self):
        unit = self.unit()
        other = copy.deepcopy(unit); other["id"] = "duplicate"
        with self.assertRaisesRegex(Invalid, "only once"):
            self.plan([unit, other])
        unit["evaluation"] = unit["campaign"] + "/scores"
        with self.assertRaisesRegex(Invalid, "overlap"):
            self.plan([unit])


if __name__ == "__main__":
    unittest.main()
