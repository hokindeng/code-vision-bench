"""Meaningful failure/recovery tests; no network model service or GPU is used."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

from agent_video_bench.campaign import backup, controller_lock, open_campaign, prepare, seal
from agent_video_bench.common import Invalid, LimitReached, NeedsReview, digest, file_hash, load_json, tree_manifest, write_json
from agent_video_bench.config import DEFAULT_LIMITS, freeze_identity, validate
from agent_video_bench.evaluation import evaluate, fixed_fallback, validate_scores
from agent_video_bench.fixtures import PROGRAM, demo_config, make_samples
from agent_video_bench.isolation import IsolatedPython
from agent_video_bench.ledger import Ledger
from agent_video_bench.manifest import Sample, validate_manifest
from agent_video_bench.provider import raw_usage, reconcile
from agent_video_bench.statistics import holm, paired_cluster_interval, paired_cluster_randomization
from agent_video_bench.tasks import TASKS, validate_prediction
from agent_video_bench.trial import CpuPool, Trial
from agent_video_bench.worker import export_bundle, import_results, reuse_results, worker_once


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="avb-test-")
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def prepared(self, tasks=("V08",), arms=("native",)):
        paths = make_samples(self.root / "data", tasks)
        prepare(self.root / "campaign", demo_config(arms=list(arms)), paths)
        return open_campaign(self.root / "campaign")

    def trial(self, tasks=("V08",), arms=("native",)):
        locked, ledger, samples = self.prepared(tasks, arms)
        job = ledger.store.jobs(ledger.campaign)[0]["id"]
        ledger.claim(job, "test")
        return Trial(self.root / "campaign", ledger, job, "test", next(iter(samples.values())), CpuPool(1))


class Contracts(TemporaryCase):
    def test_long_video_program_allowance_stays_inside_episode(self):
        config = demo_config()
        config['planned_trials'] = 1
        config['limits'].update(code_wall_seconds=2400, episode_wall_seconds=3600)
        self.assertEqual(freeze_identity(config)['limits']['code_wall_seconds'], 2400)
        config['limits']['code_wall_seconds'] = 3601
        with self.assertRaisesRegex(Invalid, 'code timeout'):
            freeze_identity(config)
        config['limits'].update(code_wall_seconds=2400, episode_wall_seconds=1800)
        with self.assertRaisesRegex(Invalid, 'code timeout'):
            freeze_identity(config)

    def test_all_nine_complete_outputs_and_invalid_alternatives(self):
        paths = make_samples(self.root / "data")
        for path in paths:
            sample = Sample(path)
            task = sample.manifest["task_id"]
            out = self.root / task
            fixed_fallback(sample.manifest, out, {"kind": "fixed-v1", "depth_metres": 1.0})
            self.assertTrue(validate_prediction(sample.manifest, out)["valid"])
            prediction = load_json(out / "prediction.json")
            if task == "V01":
                np.save(out / prediction["masks"][0]["path"], np.full((24, 32), 2, dtype=np.uint8))
            elif task == "V02":
                prediction["boxes"].pop()
            elif task == "V03":
                prediction["detections"] = [{"frame": 0, "id": 1, "box": [1, 2, 3, 4], "score": 0.5}] * 2
            elif task == "V04":
                prediction["query_ids"].reverse()
            elif task == "V05":
                np.save(out / prediction["flows"][0]["path"], np.zeros((24, 32, 2), dtype=np.int32))
            elif task == "V06":
                np.save(out / prediction["depths"][0]["path"], np.zeros((24, 32), dtype=np.float32))
            elif task == "V07":
                prediction["poses"][0]["matrix"][0][0] = -1
            elif task == "V08":
                prediction["count"] = True
            elif task == "V09":
                prediction["moments"] = [{"start_s": 0, "end_s": 2, "score": 0.5}]
            write_json(out / "prediction.json", prediction)
            with self.subTest(task=task), self.assertRaises(Invalid):
                validate_prediction(sample.manifest, out)

    def test_nonfinite_pickle_and_symlinks_are_rejected(self):
        sample = Sample(make_samples(self.root / "data", ["V05"])[0])
        out = self.root / "predictions"
        fixed_fallback(sample.manifest, out, {"kind": "fixed-v1"})
        p = out / "000000.npy"
        np.save(p, np.full((24, 32, 2), np.nan, dtype=np.float32))
        with self.assertRaises(Invalid):
            validate_prediction(sample.manifest, out)
        np.save(p, np.array([{"payload": "must not unpickle"}], dtype=object))
        with self.assertRaises(Invalid):
            validate_prediction(sample.manifest, out)
        p.unlink()
        p.symlink_to(out / "000001.npy")
        with self.assertRaises(Invalid):
            validate_prediction(sample.manifest, out)

    def test_unknown_gt_fields_and_future_frames_are_rejected(self):
        sample = Sample(make_samples(self.root / "data", ["V02"])[0])
        changed = copy.deepcopy(sample.manifest)
        changed["inputs"]["gt"] = [1, 2, 3]
        with self.assertRaises(Invalid):
            validate_manifest(changed)
        with self.assertRaises(Invalid):
            sample.observed_frames([1], cursor=0)
        view = sample.stage(self.root / "revealed", 0)
        self.assertEqual([x["index"] for x in view["frames"]], [0])
        self.assertFalse((self.root / "revealed" / sample.manifest["frames"][1]["path"]).exists())
        self.assertNotIn("provenance", view)

    def test_changed_input_and_duplicate_json_are_rejected(self):
        sample = Sample(make_samples(self.root / "data", ["V08"])[0])
        p = sample.root / sample.manifest["frames"][0]["path"]
        p.write_bytes(p.read_bytes() + b"changed")
        with self.assertRaises(Invalid):
            sample.verify()
        j = self.root / "bad.json"
        j.write_text('{"x":1,"x":2}')
        with self.assertRaises(Invalid):
            load_json(j)
        from agent_video_bench.common import finite
        with self.assertRaises(Invalid):
            finite(10**500, "unbounded count")

    def test_design_config_and_unapproved_real_execution_are_rejected(self):
        with self.assertRaises(Invalid):
            validate({"schema": "design-review", "execution_enabled": False}, for_execution=True)
        config = demo_config()
        config["planned_trials"] = 1
        config = freeze_identity(config)
        config["execution_enabled"] = False
        with self.assertRaises(Invalid):
            validate(config, for_execution=True)
        config["execution_enabled"] = True
        config["mode"] = "development"
        config["provider"] = {"kind": "responses", "model": "test-only", "endpoint_env": "AVB_TEST_ENDPOINT",
                              "key_env": "AVB_TEST_KEY", "usage_endpoint_env": "AVB_TEST_USAGE",
                              "accepted_returned_models": ["test-only"]}
        config["pricing"] = {"input_usd_per_million": 1, "output_usd_per_million": 2, "evidence_sha256": "0" * 64}
        config["limits"]["episode_usd_micros"] = 200000
        with self.assertRaises(Invalid):
            validate(config, for_execution=True)


class Accounting(TemporaryCase):
    def fake_ledger(self, arm="native"):
        # Counter tests only: no ModelAPI or transport is constructed.
        config = demo_config()
        config["planned_trials"] = 1
        config["limits"].update(campaign_usd_micros=10, episode_usd_micros=10, api_concurrency=16)
        ledger = Ledger(self.root / "ledger", config, "accounting-test")
        job = ledger.enqueue({"arm": arm})
        self.assertTrue(ledger.claim(job, "test"))
        return ledger, job

    def test_parallel_reservations_cannot_overspend(self):
        ledger, job = self.fake_ledger()
        def reserve(i):
            try:
                return ledger.reserve_model(job, "test", f"model:{i}", {"agent_calls": 1, "usd_micros": 3})
            except LimitReached:
                return None
        with ThreadPoolExecutor(max_workers=10) as pool:
            admitted = list(pool.map(reserve, range(10)))
        self.assertEqual(sum(x is not None for x in admitted), 3)
        self.assertEqual(ledger.summary()["usage"]["usd_micros"], 9)

    def test_one_pass_reservation_is_atomic(self):
        ledger, job = self.fake_ledger("one_pass")
        def reserve(i):
            try:
                return ledger.reserve_model(job, "test", f"model:{i}", {"agent_calls": 1})
            except LimitReached:
                return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            admitted = list(pool.map(reserve, range(8)))
        self.assertEqual(sum(x is not None for x in admitted), 1)

    def test_duplicate_request_reuses_identity(self):
        ledger, job = self.fake_ledger()
        first = ledger.reserve_model(job, "test", "model:0", {"agent_calls": 1, "usd_micros": 3})
        again = ledger.reserve_model(job, "test", "model:0", {"agent_calls": 1, "usd_micros": 3})
        self.assertEqual(first["id"], again["id"])
        self.assertEqual(len(ledger.store.attempts(job)), 1)

    def test_unknown_request_blocks_entire_batch_without_retry(self):
        ledger, job = self.fake_ledger()
        old = ledger.reserve_model(job, "test", "model:0", {"agent_calls": 1, "usd_micros": 3})
        recovered = reconcile(ledger)
        self.assertEqual(recovered["unresolved_requests"], 1)
        self.assertTrue(ledger.blocked())
        with self.assertRaises(NeedsReview):
            ledger.reserve_model(job, "test", "model:1", {"agent_calls": 1})
        self.assertEqual(ledger.store.attempts(job)[0]["id"], old["id"])
        self.assertEqual(ledger.summary()["usage"]["usd_micros"], 3)

    def test_usage_over_reservation_is_accounted_and_blocks(self):
        ledger, job = self.fake_ledger()
        attempt = ledger.reserve_model(job, "test", "model:0", {"agent_calls": 1, "usd_micros": 3})
        self.assertTrue(ledger.complete_model(attempt, {"received": True}, {"agent_calls": 1, "usd_micros": 4}))
        self.assertTrue(ledger.blocked())
        self.assertEqual(ledger.summary()["usage"]["usd_micros"], 4)

    def test_missing_or_inconsistent_usage_cannot_be_treated_as_free(self):
        with self.assertRaises(NeedsReview):
            raw_usage({"error": "HTTP failure"}, {"input_usd_per_million": 0, "output_usd_per_million": 0}, 0)
        with self.assertRaises(NeedsReview):
            raw_usage({"usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 2}},
                      {"input_usd_per_million": 0, "output_usd_per_million": 0}, 0)


class Isolation(TemporaryCase):
    def execute(self, code, **limits):
        inputs, work = self.root / "input", self.root / "work"
        inputs.mkdir(exist_ok=True)
        work.mkdir(exist_ok=True)
        (inputs / "public.txt").write_text("allowed")
        (work / "program.py").write_text(code)
        return IsolatedPython({**DEFAULT_LIMITS, **limits}).execute(inputs, work, cpus=sorted(os.sched_getaffinity(0))[:2])

    def test_gt_other_jobs_environment_network_and_processes_are_hidden(self):
        private = self.root / "gt-and-other-trial.txt"
        private.write_text("test sentinel, not real GT")
        code = '''import json,os,socket,subprocess
from pathlib import Path
result={'public':Path(os.environ['AVB_INPUT'],'public.txt').read_text(),'private':Path(PRIVATE).exists(), 'credentials': 'AVB_TEST_SENTINEL' in os.environ}
for name,action in [('network',lambda:socket.socket()),('child',lambda:subprocess.run(['/usr/bin/true']))]:
    try: action(); result[name]='unexpected access'
    except OSError: result[name]='blocked'
Path(os.environ['AVB_WORK'],'result.json').write_text(json.dumps(result))
'''.replace("PRIVATE", repr(str(private)))
        os.environ["AVB_TEST_SENTINEL"] = "not-a-real-credential"
        try:
            result = self.execute(code)
        finally:
            os.environ.pop("AVB_TEST_SENTINEL")
        self.assertEqual(result["returncode"], 0, result)
        observed = load_json(self.root / "work" / "result.json")
        self.assertEqual(observed, {"public": "allowed", "private": False, "credentials": False, "network": "blocked", "child": "blocked"})

    def test_timeout_and_memory_limit_stop_execution(self):
        result = self.execute("while True: pass", code_wall_seconds=1)
        self.assertNotEqual(result["returncode"], 0)
        result = self.execute("x=bytearray(512*1024*1024)", code_memory_mb=128)
        self.assertNotEqual(result["returncode"], 0)

    def test_single_file_and_total_workspace_limits(self):
        result = self.execute("open('large','wb').write(b'x'*2000000)", code_file_bytes=1000000)
        self.assertNotEqual(result["returncode"], 0)
        (self.root / "work" / "large").unlink(missing_ok=True)
        try:
            result = self.execute("from pathlib import Path\nfor i in range(6): Path(str(i)).write_bytes(b'x'*200000)", code_file_bytes=500000, work_bytes=500000)
        except Invalid:
            pass
        else:
            self.assertTrue(result["workspace_guard_triggered"])

    def test_causal_commits_reject_later_mutation(self):
        trial = self.trial(("V02",))
        result = asyncio.run(trial.execute(PROGRAM))
        self.assertTrue(result["valid"], result)
        self.assertEqual(trial.cursor(), 3)
        self.assertEqual(trial.ledger.job_usage(trial.job)["code_calls"], 1)
        self.assertEqual(trial.ledger.code_execution(trial.job)["completed_receipts"], 3)
        (trial.root / "causal" / "0" / "prediction.json").write_text('{"box":[1,1,1,1]}')
        with self.assertRaises(Invalid):
            trial.cursor()

    def test_causal_uncommitted_prediction_is_scratch(self):
        trial = self.trial(("V02",))
        write_json(trial.root / "causal" / "0" / "prediction.json", {"box": [0, 0, 0, 0]})
        result = asyncio.run(trial.execute(PROGRAM))
        self.assertTrue(result["valid"], result)
        self.assertEqual(trial.cursor(), 3)

    def test_cancelled_program_releases_cpu_only_after_stopping(self):
        trial = self.trial()
        async def exercise():
            running = asyncio.create_task(trial.execute("while True: pass"))
            await asyncio.sleep(.3)
            self.assertTrue(trial.cpu_pool.queue.empty())
            started = time.monotonic()
            running.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await running
            self.assertLess(time.monotonic() - started, 3)
            self.assertFalse(trial.cpu_pool.queue.empty())
        asyncio.run(exercise())


class ProviderTransport(TemporaryCase):
    def transport_trial(self):
        sample = Sample(make_samples(self.root / "data", ["V08"])[0])
        config = demo_config(arms=["one_pass"])
        config["planned_trials"] = 1
        config["provider"] = {"kind": "responses", "model": "unit-service", "accepted_returned_models": ["unit-service"],
                              "endpoint_env": "AVB_UNIT_ENDPOINT", "key_env": "AVB_UNIT_KEY", "usage_endpoint_env": "AVB_UNIT_USAGE"}
        config["pricing"] = {"input_usd_per_million": 1, "output_usd_per_million": 2}
        config["limits"].update(campaign_usd_micros=2000000, episode_usd_micros=2000000)
        ledger = Ledger(self.root / "campaign", config, "mock-transport-only")
        job = ledger.enqueue({"arm": "one_pass"})
        ledger.claim(job, "test")
        return Trial(self.root / "campaign", ledger, job, "test", sample, CpuPool(1))

    def exercise(self, handler, callback):
        import httpx
        from inspect_ai.model import ChatMessageUser, GenerateConfig
        from agent_video_bench.provider import AdmissionGate, GATES, TRIALS, MeteredModelAPI
        trial = self.transport_trial()
        transport = httpx.MockTransport(handler)
        original_client = httpx.AsyncClient
        def client(*args, **kwargs):
            return original_client(*args, transport=transport, **kwargs)
        async def usage(_):
            return {"month_from": "unit-test", "monthly_usd": 10, "everyone_spent_usd": 0, "you_spent_usd": 0}
        async def run():
            TRIALS[trial.job] = trial
            GATES[trial.ledger.campaign] = AdmissionGate(trial.ledger)
            try:
                api = MeteredModelAPI("unit-service", trial_key=trial.job)
                async def generate():
                    return await api.generate([ChatMessageUser(content="Engineering fixture only")], [], "auto", GenerateConfig(max_retries=0))
                await callback(trial, generate)
            finally:
                TRIALS.pop(trial.job)
                GATES.pop(trial.ledger.campaign)
        with mock.patch.dict(os.environ, {"AVB_UNIT_ENDPOINT": "https://unit.invalid/responses", "AVB_UNIT_USAGE": "https://unit.invalid/usage", "AVB_UNIT_KEY": "unit-test-only-not-a-credential"}), mock.patch("agent_video_bench.provider.httpx.AsyncClient", client), mock.patch("agent_video_bench.provider.usage_snapshot", usage):
            asyncio.run(run())

    def test_received_usage_is_billed_once_and_reply_replays(self):
        import httpx
        seen = []
        def handler(request):
            seen.append(request)
            return httpx.Response(200, json={"id": "unit-response", "model": "unit-service", "output": [],
                                            "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5}})
        async def exercise(trial, generate):
            first = await generate()
            trial.model_step = 0
            second = await generate()
            self.assertEqual(first.model_dump(), second.model_dump())
            self.assertEqual(trial.ledger.summary()["usage"]["usd_micros"], 8)
            self.assertEqual(len(seen), 1)
        self.exercise(handler, exercise)

    def test_unknown_transport_sends_once_and_blocks(self):
        import httpx
        seen = []
        def handler(request):
            seen.append(request)
            raise httpx.ReadTimeout("unit timeout, no real network", request=request)
        async def exercise(trial, generate):
            with self.assertRaises(NeedsReview):
                await generate()
            self.assertTrue(trial.ledger.blocked())
            trial.model_step = 0
            with self.assertRaises(NeedsReview):
                await generate()
            self.assertEqual(len(seen), 1)
        self.exercise(handler, exercise)

    def test_returned_model_change_is_charged_and_blocks(self):
        import httpx
        def handler(request):
            return httpx.Response(200, json={"id": "unit-response", "model": "unexpected-model", "output": [],
                                            "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5}})
        async def exercise(trial, generate):
            with self.assertRaises(NeedsReview):
                await generate()
            self.assertTrue(trial.ledger.blocked())
            self.assertEqual(trial.ledger.summary()["usage"]["usd_micros"], 8)
            self.assertEqual(trial.ledger.summary()["unresolved_requests"], 0)
        self.exercise(handler, exercise)


class Integration(TemporaryCase):
    def command(self, *args, env=None, timeout=90):
        return subprocess.run([sys.executable, "-m", "agent_video_bench", *map(str, args)],
                              capture_output=True, text=True, env=env, timeout=timeout, check=False)

    def test_inspect_all_nine_tasks_one_pass_and_native_then_replay(self):
        result = self.command("demo", self.root / "demo")
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout[-2000:])
        root = self.root / "demo" / "campaign"
        _, ledger, _ = open_campaign(root)
        self.assertEqual(ledger.summary()["states"], {"completed": 18})
        self.assertEqual(ledger.summary()["usage"]["agent_calls"], 45)
        self.assertEqual(ledger.summary()["usage"]["usd_micros"], 0)
        self.assertEqual(ledger.summary()["code_execution"]["completed_receipts"], 26)
        self.assertEqual(ledger.summary()["code_execution"]["unresolved_invocations"], 0)
        self.assertTrue(all(m["usage"]["code_calls"] == 1 for m in load_json(root / "prediction-seal.json")["members"]))
        self.assertEqual(len(list((root / "inspect-logs").glob("*.eval"))), 18)
        before = tree_manifest(root / "trials")
        replay = self.command("resume", root)
        self.assertEqual(replay.returncode, 0, replay.stderr)
        self.assertEqual(before, tree_manifest(root / "trials"))
        self.assertEqual(open_campaign(root)[1].summary()["usage"]["agent_calls"], 45)
        evaluated = evaluate(root, self.root / "rescored")
        self.assertEqual(evaluated["valid_trials"], 18)
        self.assertFalse(evaluated["official_benchmark_result"])
        backup(root, self.root / "backup")
        self.assertEqual(open_campaign(self.root / "backup")[1].summary()["states"], {"completed": 18})

    def test_crash_after_response_recovers_without_duplicate_call(self):
        self.prepared()
        root = self.root / "campaign"
        result = self.command("run", root, env={**os.environ, "AVB_TEST_CRASH_AFTER_RECEIPT": "1"})
        self.assertEqual(result.returncode, 86, result.stderr)
        responses = list(root.glob("trials/*/requests/*/response.json"))
        self.assertEqual(len(responses), 1)
        original = file_hash(responses[0])
        resumed = self.command("resume", root)
        self.assertEqual(resumed.returncode, 0, resumed.stderr + resumed.stdout[-3000:])
        _, ledger, _ = open_campaign(root)
        self.assertEqual(ledger.summary()["states"], {"completed": 1})
        self.assertEqual(ledger.summary()["usage"]["agent_calls"], 4)
        self.assertEqual(file_hash(responses[0]), original)
        self.assertEqual(len(list(root.glob("trials/*/requests/*/response.json"))), 4)

    def test_seal_requires_complete_denominator_and_preserves_failures(self):
        _, ledger, _ = self.prepared(arms=("native", "one_pass"))
        with self.assertRaises(NeedsReview):
            seal(self.root / "campaign")
        for row in ledger.store.jobs(ledger.campaign):
            ledger.claim(row["id"], "test")
            ledger.finish(row["id"], "test", "failed", detail="deliberate engineering failure")
        result = seal(self.root / "campaign")
        self.assertEqual(result["planned_trials"], 2)
        result = evaluate(self.root / "campaign", self.root / "evaluation")
        self.assertEqual(result["planned_trials"], 2)
        self.assertEqual(result["valid_trials"], 0)

    def test_controller_lock_excludes_duplicate_controller(self):
        with controller_lock(self.root / "campaign"):
            with self.assertRaises(NeedsReview):
                with controller_lock(self.root / "campaign"):
                    pass

    def test_expert_spool_is_idempotent_and_bound_to_input_identity(self):
        _, ledger, _ = self.prepared()
        spec = {"schema": "avb.expert-worker.v1", "kind": "fixture", "execution_enabled": True,
                "identity": {"model_id": "engineering-fixture", "source_commit": "fixture-v1", "environment_sha256": "fixture",
                             "weights_sha256": "no-weights", "protocol_acceptance_sha256": "synthetic-only"},
                "max_jobs": 1, "job_timeout_seconds": 10}
        write_json(self.root / "worker-spec.json", spec)
        export_bundle(self.root / "campaign", self.root / "worker-spec.json", self.root / "bundle")
        request = load_json(self.root / "bundle" / "bundle.json")["requests"][0]
        first = worker_once(self.root / "bundle", self.root / "worker", request)
        second = worker_once(self.root / "bundle", self.root / "worker", request)
        self.assertEqual(first, second)
        self.assertEqual(first["gpu_forwards"], 0)
        self.assertEqual(first["state"], "completed")
        # Simulate a worker dying after its receipt, before its state update.
        state = load_json(self.root / "worker" / "worker-state.json")
        state["jobs"][request] = {"state": "running"}
        write_json(self.root / "worker" / "worker-state.json", state)
        self.assertEqual(first, worker_once(self.root / "bundle", self.root / "worker", request))
        import_results(self.root / "campaign", self.root / "bundle", self.root / "worker", self.root / "expert")
        job = ledger.store.jobs(ledger.campaign)[0]["id"]
        ledger.claim(job, "test")
        ledger.finish(job, "test", "failed", detail="test intentionally retains a failed native trial")
        seal(self.root / "campaign")
        result = evaluate(self.root / "campaign", self.root / "evaluation", experts=[self.root / "expert"])
        self.assertEqual(result["planned_trials"], 2)
        self.assertEqual(result["valid_trials"], 1)
        self.assertFalse(result["official_benchmark_result"])
        # A harness revision can reuse this exact expert output with explicit
        # provenance, preserving the original receipt and zero new inference.
        _, _, original_samples = open_campaign(self.root / "campaign")
        config = demo_config(); config["name"] = "reused-comparison"
        prepare(self.root / "repaired", config, [s.path for s in original_samples.values()])
        reused = reuse_results(self.root / "repaired", self.root / "campaign", self.root / "expert", self.root / "reused-expert")
        self.assertEqual(reused["reused_trials"], 1)
        self.assertEqual(reused["new_gpu_forwards"], 0)
        _, new_ledger, _ = open_campaign(self.root / "repaired")
        for row in new_ledger.store.jobs(new_ledger.campaign):
            new_ledger.claim(row["id"], "test")
            new_ledger.finish(row["id"], "test", "failed", detail="separate harness fixture")
        seal(self.root / "repaired")
        scored = evaluate(self.root / "repaired", self.root / "reused-evaluation", experts=[self.root / "reused-expert"])
        self.assertEqual(scored["valid_trials"], 1)
        evidence = next((self.root / "reused-expert").glob("trials/*/reuse-evidence.json"))
        write_json(evidence, {"tampered": True})
        with self.assertRaises(Invalid):
            evaluate(self.root / "repaired", self.root / "invalid-reuse", experts=[self.root / "reused-expert"])
        (self.root / "worker" / request / "prediction" / "prediction.json").write_text('{"count":99}')
        with self.assertRaises(Invalid):
            worker_once(self.root / "bundle", self.root / "worker", request)

    def test_independent_scorer_bridge_uses_frozen_fallback_and_full_denominator(self):
        paths = make_samples(self.root / "data", ["V08"])
        script = self.root / "scorer-fixture.py"
        script.write_text('''import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--request'); p.add_argument('--output'); a=p.parse_args()
r=json.loads(Path(a.request).read_text()); records=[]; grouped={}
for m in r['members']:
 d=m['definition']; v=json.loads(Path(m['prediction_root'],'prediction.json').read_text())['count']
 score=float(np.abs(v-2)/2); metric=r['contract']['metrics'][d['task_id']]
 records.append({'job':m['job'],'metric':metric,'value':score})
 key=(d['task_id'],d['arm'],d['repeat']); grouped.setdefault(key,[]).append(score)
aggregates=[{'task_id':k[0],'arm':k[1],'repeat':k[2],'metric':r['contract']['metrics'][k[0]],'denominator':len(v),'value':float(np.mean(v))} for k,v in grouped.items()]
Path(a.output).write_text(json.dumps({'schema':'avb.scores.v1','campaign':r['campaign'],'records':records,'aggregates':aggregates}))
''')
        contract = {"aggregation": "official", "source_commit": "synthetic-bridge-test-only", "license": "synthetic fixture",
                    "source_files": {script.name: file_hash(script)}, "entrypoint": script.name,
                    "failure_policies": {"V08": {"kind": "fixed-v1"}}, "metrics": {"V08": "normalized_MAE"}}
        spec = {"schema": "avb.scorer.v1", "kind": "official_command", "contract": contract, "python": sys.executable, "timeout_seconds": 10}
        write_json(self.root / "scorer.json", spec)
        config = demo_config()
        config["evaluation_contract_sha256"] = digest(contract)
        prepare(self.root / "campaign", config, paths)
        with mock.patch("agent_video_bench.evaluation.check_annotations") as guarded:
            with self.assertRaises(Invalid):
                evaluate(self.root / "campaign", self.root / "premature", scorer_spec=self.root / "scorer.json", annotations=self.root / "gt.json")
            guarded.assert_not_called()
        _, ledger, samples = open_campaign(self.root / "campaign")
        for row in ledger.store.jobs(ledger.campaign):
            ledger.claim(row["id"], "test")
            ledger.finish(row["id"], "test", "failed", detail="deliberate infrastructure fixture")
        seal(self.root / "campaign")
        write_json(self.root / "gt.json", {"schema": "avb.annotations.v1", "samples": [
            {"sample_sha256": next(iter(samples.values())).sha256, "files": {}, "metadata": {"count": 2, "label": "GT-only-test-sentinel"}}]})
        result = evaluate(self.root / "campaign", self.root / "evaluation", scorer_spec=self.root / "scorer.json", annotations=self.root / "gt.json")
        self.assertEqual(result["planned_trials"], 2)
        self.assertEqual(result["failed_trials"], 2)
        self.assertFalse(result["official_benchmark_result"])
        self.assertEqual([r["value"] for r in result["scores"]["records"]], [1, 1])
        request = load_json(self.root / "evaluation" / "request.json")
        changed = copy.deepcopy(result["scores"])
        changed["records"].pop()
        with self.assertRaises(Invalid):
            validate_scores(changed, request)


class Statistics(unittest.TestCase):
    def test_cluster_pairing_keeps_renderings_together(self):
        pairs = [{"id": "a-clean", "source_family": "a", "left": 1, "right": 0},
                 {"id": "a-final", "source_family": "a", "left": 1, "right": 0},
                 {"id": "b", "source_family": "b", "left": 1, "right": 0}]
        def aggregate(records, weights):
            self.assertEqual(weights[0], weights[1])
            return np.average(records, weights=weights)
        result = paired_cluster_interval(pairs, aggregate, seed=42, draws=100)
        self.assertEqual(result["source_families"], 2)
        self.assertEqual(result["ci95"], [1, 1])
        self.assertGreater(paired_cluster_randomization(pairs, aggregate, seed=42, draws=100)["p_value"], 0)
        self.assertEqual(holm({"a": .01, "b": .04, "c": .03}), {"a": .03, "c": .06, "b": .06})


if __name__ == "__main__":
    unittest.main(verbosity=2)
