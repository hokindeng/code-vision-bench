"""Real ledgers and seals with simulated costs; no provider or cloud calls."""
import asyncio
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench import allocation, pipeline
from agent_video_bench.campaign import seal
from agent_video_bench.common import Invalid, LimitReached, NeedsReview, digest, load_json, write_json
from agent_video_bench.fixtures import demo_config
from agent_video_bench.ledger import Ledger


ROOT = Path(__file__).resolve().parents[3]


class SequentialAllocationTests(unittest.TestCase):
    def test_error_recovery_uses_total_ceiling_without_reserving_every_future_unit(self):
        from agent_video_bench.accounting_recovery import validate_recovery_budget
        first, one, _, _ = self.campaign('first')
        second, two, _, _ = self.campaign('second')
        intent={'plan':{'budget_enrollment':'sequential_units'}}
        suite={'preparation_sha256':digest(intent)}
        write_json(self.root/'suite/preparation-intent.json',intent)
        document=load_json(self.allocation/'allocation.json')
        approval={'total_allocation_usd_micros':10_000_000,'api_cap_usd_micros':10_000_000}
        campaigns=[(first,one),(second,two)]
        validate_recovery_budget(self.root/'suite',suite,campaigns,document,approval)
        self.assertEqual(allocation.summary(self.allocation)['enrolled_trials'],0)
        for case in ['raised_total','unbound_plan','wrong_allocation','oversized_unit','wrong_enrollment']:
            with self.subTest(case=case):
                s,a,c=copy.deepcopy(suite),copy.deepcopy(approval),copy.deepcopy(campaigns)
                if case=='raised_total':a['total_allocation_usd_micros']+=1
                elif case=='unbound_plan':s['preparation_sha256']='0'*64
                elif case=='wrong_allocation':c[0][1]['config']['authorization']['allocation_sha256']='0'*64
                elif case=='oversized_unit':c[0][1]['config']['limits']['campaign_usd_micros']=11_000_000
                else:
                    changed={'plan':{'budget_enrollment':'all_upfront'}}
                    write_json(self.root/'suite/preparation-intent.json',changed)
                    s['preparation_sha256']=digest(changed)
                with self.assertRaises(Invalid):
                    validate_recovery_budget(self.root/'suite',s,c,document,a)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.allocation = self.root / 'allocation'
        plan = load_json(Path(__file__).with_name('allocation-plan.json'))
        plan['api_cap_usd'] = 10
        self.identity = allocation.initialize(self.allocation, plan,
            {'approved_by': 'operator', 'reference': 'Zero-network engineering fixture'})
        self.opened = {}
        def opener(path, **kwargs):
            return self.opened[str(Path(path))]
        for target in ['agent_video_bench.campaign.open_campaign', 'agent_video_bench.pipeline.open_campaign']:
            helper = patch(target, side_effect=opener)
            helper.start(); self.addCleanup(helper.stop)
        environment = patch.dict(os.environ, {'AVB_TEST_ALLOCATION': str(self.allocation)})
        environment.start(); self.addCleanup(environment.stop)

    def campaign(self, name):
        path = self.root / name
        config = demo_config(arms=['native'])
        config.update(mode='development', planned_trials=1,
            provider={'kind': 'responses', 'model': 'us.openai.gpt-6.3-astra'},
            authorization={'allocation_sha256': self.identity, 'allocation_root_env': 'AVB_TEST_ALLOCATION'})
        config['limits'].update(campaign_usd_micros=8_000_000, episode_usd_micros=8_000_000)
        definition = {'sample_id': name, 'sample_sha256': digest(name), 'arm': 'native', 'repeat': 0,
                      'source_family': name, 'split': 'discovery-dev', 'task_id': 'V08'}
        locked = {'schema': 'avb.locked.v1', 'campaign': digest({'fixture': name}), 'config': config,
                  'trials': [definition], 'samples': [{'id': name, 'sha256': digest(name)}]}
        write_json(path / 'locked.json', locked)
        ledger = Ledger(path, config, locked['campaign'])
        job = ledger.enqueue(definition)
        self.opened[str(path)] = locked, ledger, {}
        return path, locked, ledger, job

    def test_next_cap_fits_only_after_verified_seal_and_original_settlement(self):
        first, locked, ledger, job = self.campaign('first')
        second, _, _, _ = self.campaign('second')
        preview = allocation.preview_enrollment(self.allocation, [first, second])
        self.assertEqual(preview['planned_trials'], 2)
        self.assertEqual(allocation.summary(self.allocation)['enrolled_trials'], 0)
        allocation.enroll(self.allocation, first)
        admission = allocation.enrollment_evidence(self.allocation, first)
        with self.assertRaises(LimitReached):
            allocation.enroll(self.allocation, second)
        self.assertTrue(ledger.claim(job, 'fixture'))
        usage = {'agent_calls': 1, 'input_tokens': 1, 'output_tokens': 1, 'image_views': 0, 'usd_micros': 2_000_000}
        attempt = ledger.reserve_model(job, 'fixture', 'model:0', usage)
        ledger.complete_model(attempt, {'engineering_fixture': True}, usage)
        ledger.finish(job, 'fixture', 'failed', detail='Explicit synthetic failure retained')
        seal(first)
        stage = {'kind': 'allocation_settle', 'arguments': {'campaign': str(first)}}
        receipt = asyncio.run(pipeline._execute(stage, self.root / 'pipeline'))
        self.assertEqual(receipt['settlement']['released_usd_micros'], 6_000_000)
        self.assertEqual(allocation.enrollment_evidence(self.allocation, first), admission)
        self.assertEqual(asyncio.run(pipeline._execute(stage, self.root / 'pipeline')), receipt)
        allocation.enroll(self.allocation, second)
        self.assertEqual(allocation.summary(self.allocation)['unallocated_usd_micros'], 0)
        state = load_json(self.allocation / 'registry.json')
        state['settlements'][locked['campaign']]['actual_usd_micros'] = 0
        write_json(self.allocation / 'registry.json', state)
        with self.assertRaisesRegex(Invalid, 'settlement changed'):
            allocation.settlement_evidence(self.allocation, first)

    def test_preview_rejects_later_duplicate_before_reserving_any_cap(self):
        first, one, _, _ = self.campaign('first')
        second, two, ledger, _ = self.campaign('second')
        changed = copy.deepcopy(two)
        changed['trials'] = copy.deepcopy(one['trials'])
        self.opened[str(second)] = changed, ledger, {}
        with self.assertRaisesRegex(Invalid, 'Duplicate trial'):
            allocation.preview_enrollment(self.allocation, [first, second])
        self.assertEqual(allocation.summary(self.allocation)['enrolled_trials'], 0)

    def test_next_unit_cannot_register_through_unresolved_global_hold(self):
        path, _, _, _ = self.campaign('later')
        allocation.hold(self.allocation, 'Unknown original reply', {'request': 'fixture-original'})
        stage = {'kind': 'allocation_enroll', 'arguments': {'campaign': str(path)}}
        with self.assertRaises(NeedsReview):
            asyncio.run(pipeline._execute(stage, self.root / 'pipeline'))
        self.assertEqual(allocation.summary(self.allocation)['enrolled_trials'], 0)


if __name__ == '__main__':
    unittest.main()
