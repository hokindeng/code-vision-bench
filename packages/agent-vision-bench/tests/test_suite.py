"""Config-driven execution, denominator preservation, and crash recovery."""
import asyncio
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from agent_video_bench.common import Invalid, NeedsReview, load_json, write_json
from agent_video_bench.fixtures import demo_config, make_samples
from agent_video_bench.suite import prepare_suite, run_suite, suite_status


class SuiteTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'suite'

    def plan(self, tasks=('V04', 'V08')):
        units = []
        for task in tasks:
            folder = self.root / 'recipes' / task
            paths = make_samples(folder / 'data', [task])
            write_json(folder / 'samples.json', paths)
            write_json(folder / 'config.json', demo_config(name='configured-' + task))
            spec = {'schema': 'avb.expert-worker.v1', 'kind': 'fixture', 'execution_enabled': True,
                    'identity': {k: 'synthetic-' + k for k in
                        ('model_id', 'source_commit', 'environment_sha256', 'weights_sha256', 'protocol_acceptance_sha256')},
                    'max_jobs': 1, 'job_timeout_seconds': 10}
            write_json(folder / 'expert.json', spec)
            units.append({'id': task, 'config': str(folder / 'config.json'), 'samples': str(folder / 'samples.json'),
                          'experts': [{'placement': 'local', 'spec': str(folder / 'expert.json')}], 'backup': True})
        return {'schema': 'avb.suite-plan.v1', 'name': 'suite-acceptance', 'execution_enabled': True,
                'deadline_epoch': time.time() + 300, 'units': units}

    def test_two_configured_units_finish_and_resume_without_reexecution(self):
        plan = self.plan()
        prepared = prepare_suite(self.output, plan)
        self.assertEqual((prepared['planned_inputs'], prepared['planned_trials']), (2, 4))
        result = asyncio.run(run_suite(self.output))
        self.assertFalse(result['needs_review'])
        self.assertEqual(result['pipeline']['completed_stages'], 16)
        self.assertEqual(result['report']['planned_outputs'], 6)
        self.assertEqual(load_json(self.output / 'results.json')['failed_outputs'], 0)
        for task in ('V04', 'V08'):
            evaluation = load_json(self.output / 'units' / task / 'evaluation/evaluation.json')
            self.assertEqual(evaluation['planned_trials'], 3)
            self.assertTrue(evaluation['synthetic'])
        with patch('agent_video_bench.runner.run_async', side_effect=AssertionError('No second model run')), \
                patch('agent_video_bench.worker.worker_once', side_effect=AssertionError('No second expert run')):
            replay = asyncio.run(run_suite(self.output))
        self.assertFalse(replay['needs_review'])
        self.assertTrue(all(row['replayed'] for row in replay['pipeline']['stages']))
        prepare_suite(self.output, plan)
        config = Path(plan['units'][0]['config'])
        changed = load_json(config); changed['generation']['temperature'] = 0.5
        write_json(config, changed)
        with self.assertRaisesRegex(Invalid, 'input changed'):
            suite_status(self.output)

    def test_preparation_adopts_completed_campaign_after_controller_crash(self):
        plan = self.plan(tasks=('V04',))
        import agent_video_bench.suite as module
        original = module.prepare
        def crash(*args, **kwargs):
            original(*args, **kwargs)
            raise SystemExit('exit after non-paid preparation was durable')
        with patch.object(module, 'prepare', side_effect=crash), self.assertRaises(SystemExit):
            prepare_suite(self.output, plan)
        with patch.object(module, 'prepare', side_effect=AssertionError('Original campaign must be adopted')):
            recovered = prepare_suite(self.output, plan)
        self.assertEqual(recovered['planned_trials'], 2)
        self.assertEqual(recovered['pipeline']['completed_stages'], 0)

    def test_analysis_consumes_original_pipeline_receipt_and_rejects_changed_scores(self):
        from agent_video_bench.analysis import verify_evaluation_receipt
        prepared = prepare_suite(self.output, self.plan(tasks=('V08',)))
        result = asyncio.run(run_suite(self.output))
        self.assertFalse(result['needs_review'])
        pipeline = load_json(self.output / 'pipeline/pipeline.json')
        stage = next(s for s in pipeline['stages'] if s['kind'] == 'evaluate')
        verify_evaluation_receipt(self.output / 'pipeline', stage)
        independent = '''import importlib.abc,json,sys
class IndependentScorer(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'code_vision', 'inspect_ai'} or fullname == 'agent_video_bench.pipeline':
            raise ImportError('Independent statistics imported the Agent runtime: ' + fullname)
sys.meta_path.insert(0, IndependentScorer())
from agent_video_bench.analysis import verify_evaluation_receipt
verify_evaluation_receipt(sys.argv[1], json.loads(sys.argv[2]))
'''
        checked = subprocess.run([sys.executable, '-c', independent,
                                  str(self.output / 'pipeline'), json.dumps(stage)],
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(checked.returncode, 0, checked.stderr[-2000:])
        # The consumer must use the producer's actual receipt, and must still
        # reject a score mutation after the complete workflow has finished.
        path = Path(stage['arguments']['output']) / 'evaluation.json'
        changed = load_json(path)
        changed['records'][0]['contract_valid'] = not changed['records'][0]['contract_valid']
        write_json(path, changed)
        with self.assertRaises(Invalid):
            verify_evaluation_receipt(self.output / 'pipeline', stage)

    def test_disabled_plan_and_partial_preparation_fail_closed(self):
        plan = self.plan(tasks=('V08',)); plan['execution_enabled'] = False
        prepare_suite(self.output, plan)
        with patch('agent_video_bench.runner.run_async', side_effect=AssertionError('No model calls')), \
                self.assertRaisesRegex(Invalid, 'disabled'):
            asyncio.run(run_suite(self.output))
        changed = copy.deepcopy(plan); changed['execution_enabled'] = True
        with self.assertRaises(Invalid):
            prepare_suite(self.output, changed)
        other = self.root / 'partial'
        write_json(other / 'unrelated.json', {'keep': True})
        with self.assertRaises(Invalid):
            prepare_suite(other, plan)
        self.assertEqual(load_json(other / 'unrelated.json'), {'keep': True})

    def test_sequential_units_deliver_and_settle_before_next_unit_and_resume(self):
        plan = self.plan()
        plan['budget_enrollment'] = 'sequential_units'
        prepared = prepare_suite(self.output, plan)
        self.assertEqual(prepared['pipeline']['planned_stages'], 20)
        pipeline = load_json(self.output / 'pipeline/pipeline.json')
        indexed = {s['id']: s for s in pipeline['stages']}
        self.assertEqual(indexed['V08.allocation-enroll']['depends_on'], ['V04.allocation-settle'])
        self.assertEqual(indexed['V04.allocation-settle']['depends_on'], ['V04.backup'])
        self.assertEqual(indexed['V08.expert-0-export']['depends_on'], ['V08.allocation-enroll'])
        result = asyncio.run(run_suite(self.output))
        self.assertFalse(result['needs_review'])
        self.assertEqual(result['report']['planned_outputs'], 6)
        with patch('agent_video_bench.runner.run_async', side_effect=AssertionError('No repeated Agent')), \
                patch('agent_video_bench.worker.worker_once', side_effect=AssertionError('No repeated expert')):
            replay = asyncio.run(run_suite(self.output))
        self.assertFalse(replay['needs_review'])
        self.assertTrue(all(row['replayed'] for row in replay['pipeline']['stages']))

    def test_sequential_settlement_failure_preserves_later_denominator_without_dispatch(self):
        plan = self.plan()
        plan['budget_enrollment'] = 'sequential_units'
        prepare_suite(self.output, plan)
        from agent_video_bench import pipeline as module
        original = module._execute
        async def block(stage, root):
            if stage['id'] == 'V04.allocation-settle':
                raise NeedsReview('Simulated unresolved settlement')
            return await original(stage, root)
        with patch.object(module, '_execute', side_effect=block):
            result = asyncio.run(run_suite(self.output))
        self.assertTrue(result['needs_review'])
        pending = next(c['status'] for c in result['campaigns'] if c['id'] == 'V08')
        self.assertEqual(pending['states'], {'queued': 2})
        self.assertEqual(pending['usage']['agent_calls'], 0)
        self.assertFalse((self.output / 'units/V08/expert-0-results').exists())
        self.assertEqual(result['planned_trials'], 4)
        recovered = asyncio.run(run_suite(self.output))
        self.assertFalse(recovered['needs_review'])


if __name__ == '__main__':
    unittest.main()
