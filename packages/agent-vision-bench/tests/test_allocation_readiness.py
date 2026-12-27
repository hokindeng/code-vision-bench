"""Formal work cannot bypass the approved allocation's nine-protocol gates."""
import copy
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench import allocation
from agent_video_bench.common import Invalid, NeedsReview, digest, load_json, write_json
from agent_video_bench.fixtures import demo_config
from agent_video_bench.ledger import Ledger


ROOT = Path(__file__).resolve().parents[3]
CHECKS = {'real_service_identity_usage_and_cost', 'complete_video_expert_and_scorer',
          'historical_source_exclusion', 'causal_isolation', 'background_recovery',
          'long_sample_throughput', 'second_storage_copy', 'failure_and_statistics_rules'}


class AllocationReadinessTests(unittest.TestCase):
    def fixture(self, root):
        plan = load_json(Path(__file__).with_name('allocation-plan.json'))
        identity = allocation.initialize(root, plan, {'approved_by': 'operator', 'reference': 'Zero-call test fixture'})
        readiness = {'schema': 'avb.allocation-readiness.v1', 'formal_execution_enabled': True,
                     'allocation_sha256': identity, 'task_ids': sorted(plan['formal_input_targets']),
                     'evidence': {name: {'passed': True, 'receipt_sha256': digest({'fixture': name})}
                                  for name in plan['formal_gates']}}
        return load_json(root / 'allocation.json'), readiness

    def test_allocation_identity_complete_coverage_and_all_gates_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            document, ready = self.fixture(Path(temporary))
            self.assertFalse(document['plan']['formal_execution_enabled'])
            self.assertEqual(allocation.formal_readiness(document, ready), ready)
            bad = [None, {}, {**ready, 'formal_execution_enabled': False},
                   {**ready, 'allocation_sha256': 'a' * 64},
                   {**ready, 'task_ids': ['V04']}, {**ready, 'evidence': {}}]
            for gate in ready['evidence']:
                missing = copy.deepcopy(ready); del missing['evidence'][gate]; bad.append(missing)
                failed = copy.deepcopy(ready); failed['evidence'][gate]['passed'] = False; bad.append(failed)
                unbound = copy.deepcopy(ready); unbound['evidence'][gate]['receipt_sha256'] = ''; bad.append(unbound)
            for item in bad:
                with self.subTest(item=item), self.assertRaises(Invalid):
                    allocation.formal_readiness(document, item)

    def formal_campaign(self, root, document, readiness):
        acceptance = {'schema': 'avb.formal-acceptance.v1', 'accepted': True, 'sample_sha256s': ['sample'],
                      'expert_plan': {'V04': 'fixture-expert'}, 'evaluation_contract_sha256': 'b' * 64,
                      'evidence': {name: {'passed': True, 'receipt_sha256': digest(name)} for name in CHECKS}}
        if readiness is not None:
            acceptance['allocation_readiness'] = readiness
        write_json(root / 'formal-acceptance.json', acceptance)
        return {'campaign': 'formal-fixture', 'config': {'mode': 'formal',
                    'authorization': {'allocation_sha256': digest(document), 'allocation_root_env': 'AVB_TEST_ALLOCATION'},
                    'provider': {'model': document['plan']['candidate_primary_model']},
                    'limits': {'campaign_usd_micros': 1_000_000},
                    'expert_plan': acceptance['expert_plan'], 'evaluation_contract_sha256': 'b' * 64,
                    'formal_acceptance_sha256': digest(acceptance)},
                'trials': [{'sample_sha256': 'sample', 'arm': 'native', 'repeat': 0,
                            'source_family': 'unexposed', 'split': 'sealed-confirmation', 'task_id': 'V04'}],
                'samples': [{'id': 'sample', 'sha256': 'sample'}]}

    def test_child_acceptance_alone_cannot_register_formal_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); registry = root / 'allocation'; campaign = root / 'campaign'
            document, _ = self.fixture(registry)
            locked = self.formal_campaign(campaign, document, None)
            with patch('agent_video_bench.campaign.open_campaign', return_value=(locked, None, None)):
                with self.assertRaisesRegex(Invalid, 'disabled'):
                    allocation.enroll(registry, campaign)
            self.assertEqual(allocation.summary(registry)['enrolled_trials'], 0)

    def test_frozen_readiness_admits_only_bound_campaign_and_does_not_release_hold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); registry = root / 'allocation'; campaign = root / 'campaign'
            document, ready = self.fixture(registry)
            locked = self.formal_campaign(campaign, document, ready)
            with patch('agent_video_bench.campaign.open_campaign', return_value=(locked, None, None)):
                allocation.enroll(registry, campaign)
            with patch.dict(os.environ, {'AVB_TEST_ALLOCATION': str(registry)}):
                allocation.require_enrolled(locked)
                state = load_json(registry / 'registry.json')
                del state['campaigns'][locked['campaign']]['allocation_readiness']
                write_json(registry / 'registry.json', state)
                with self.assertRaisesRegex(Invalid, 'disabled'):
                    allocation.require_enrolled(locked)
                state['campaigns'][locked['campaign']]['allocation_readiness'] = ready
                write_json(registry / 'registry.json', state)
                allocation.hold(registry, 'Original response unresolved', {'request_sha256': 'c' * 64})
                with self.assertRaises(NeedsReview):
                    allocation.require_enrolled(locked)
            # Completing readiness does not expand the original cap or mutate
            # the immutable authorization document.
            self.assertEqual(load_json(registry / 'allocation.json'), document)
            self.assertEqual(allocation.summary(registry)['api_cap_usd_micros'], 1_050_000_000)

    def test_uncertain_request_blocks_an_already_running_sibling_before_reservation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); registry = root / 'allocation'
            document, _ = self.fixture(registry)
            ledgers = []
            for name in ('first', 'sibling'):
                config = demo_config(arms=['native'])
                config.update(mode='development', planned_trials=1,
                              provider={'kind': 'responses', 'model': document['plan']['candidate_primary_model']},
                              authorization={'allocation_sha256': digest(document), 'allocation_root_env': 'AVB_TEST_ALLOCATION'})
                config['limits'].update(campaign_usd_micros=10_000_000, episode_usd_micros=10_000_000)
                definition = {'sample_id': name, 'sample_sha256': name, 'arm': 'native', 'repeat': 0,
                              'source_family': name, 'split': 'discovery-dev', 'task_id': 'V04'}
                locked = {'campaign': name, 'config': config, 'trials': [definition],
                          'samples': [{'id': name, 'sha256': name}]}
                path = root / name; write_json(path / 'locked.json', locked)
                ledger = Ledger(path, config, name); job = ledger.enqueue(definition); ledger.claim(job, 'owner')
                with patch('agent_video_bench.campaign.open_campaign', return_value=(locked, None, None)):
                    allocation.enroll(registry, path)
                ledgers.append((ledger, job))
            usage = {'agent_calls': 1, 'input_tokens': 1, 'output_tokens': 1, 'image_views': 0, 'usd_micros': 1}
            with patch.dict(os.environ, {'AVB_TEST_ALLOCATION': str(registry)}):
                first, first_job = ledgers[0]; sibling, sibling_job = ledgers[1]
                attempt = first.reserve_model(first_job, 'owner', 'model:0', usage)
                first.uncertain(attempt, 'Accounting: fixture response was lost')
                with self.assertRaisesRegex(NeedsReview, 'receipt reconciliation'):
                    sibling.reserve_model(sibling_job, 'owner', 'model:0', usage)
                self.assertEqual(sibling.store.attempts(sibling_job), [])
                self.assertEqual(first.summary()['unresolved_requests'], 1)
                self.assertEqual(len(allocation.summary(registry)['execution_holds']), 1)

    def test_hold_survives_registry_lock_contention(self):
        from agent_video_bench.campaign import controller_lock
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); self.fixture(root)
            with controller_lock(root):
                with self.assertRaises(NeedsReview):
                    allocation.hold(root, 'Unknown paid result', {'attempt_id': 'original'})
            self.assertFalse(load_json(root / 'registry.json').get('execution_holds'))
            with self.assertRaisesRegex(NeedsReview, 'receipt reconciliation'):
                allocation.check_execution_holds(root)
            self.assertEqual(len(allocation.summary(root)['execution_holds']), 1)


if __name__ == '__main__':
    unittest.main()
