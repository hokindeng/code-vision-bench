"""Conservative abandonment must retain cost, failure and immutable evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench import accounting, allocation
from agent_video_bench.accounting_recovery import recover_suite_errors
from agent_video_bench.campaign import open_campaign, prepare, seal
from agent_video_bench.common import Invalid, NeedsReview, digest, file_hash, load_json, write_json
from agent_video_bench.fixtures import demo_config, make_samples
from agent_video_bench.ledger import Ledger


class AbandonmentTests(unittest.TestCase):
    def released_fixture(self, root):
        campaign, ledger, approval = self.fixture(root)
        registry = root/'allocation'
        locked = load_json(campaign/'locked.json')
        write_json(registry/'registry.json', {'campaigns': {ledger.campaign: {'locked_sha256': digest(locked)}}})
        held = allocation.hold(registry, 'Unknown original response',
                               {'campaign': ledger.campaign, 'attempt_id': approval['attempt_id']})
        result = accounting.abandon_response(campaign, approval)
        accounting.release_abandonment_hold(registry, campaign, held['hold_sha256'], result)
        return campaign, ledger, registry, held

    def test_historical_closure_survives_later_inflight_but_not_new_uncertainty(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, ledger, registry, original = self.released_fixture(Path(temporary))
            sibling = ledger.enqueue({'sample_id': 'later', 'arm': 'native', 'repeat': 0})
            ledger.claim(sibling, 'test')
            attempt = ledger.reserve_model(sibling, 'test', 'model:0', {'agent_calls': 1, 'usd_micros': 100})
            # Normal concurrent work cannot invalidate the earlier full charge.
            self.assertEqual(allocation.execution_holds(registry), {})
            ledger.uncertain(attempt, 'Accounting: new original reply is missing')
            new = allocation.hold(registry, 'Original model request outcome unresolved; pause all allocation inference',
                {'campaign': ledger.campaign, 'job': sibling, 'attempt_id': attempt['id']})
            self.assertEqual(set(allocation.execution_holds(registry)), {new['hold_sha256']})
            with self.assertRaises(NeedsReview):
                allocation.check_execution_holds(registry)
            self.assertTrue((registry/'execution-holds'/(original['hold_sha256']+'.json')).exists())

    def test_false_legacy_check_clears_without_retrying_or_changing_failures(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign, ledger, registry, _ = self.released_fixture(root)
            sibling = ledger.enqueue({'sample_id': 'unsent', 'arm': 'one_pass', 'repeat': 0})
            ledger.claim(sibling, 'test')
            reason = 'The original campaign has unresolved accounting'
            ledger.finish(sibling, 'test', 'failed', detail='needs_review: '+reason)
            ledger.block(reason)
            before = ledger.store.jobs(ledger.campaign)
            usage = ledger.summary()['usage']
            record = accounting.clear_transient_legacy_hold_check(campaign, registry, root/'spool')
            self.assertEqual(record['requeued_trials'], 0)
            self.assertEqual(record['new_model_requests'], 0)
            self.assertEqual(ledger.store.jobs(ledger.campaign), before)
            self.assertEqual(ledger.summary()['usage'], usage)
            self.assertFalse(ledger.blocked())
            self.assertIsNone(accounting.clear_transient_legacy_hold_check(campaign, registry, root/'spool'))
            self.assertTrue(any(row['kind'] == 'legacy_hold_check_cleared_without_trial_retry'
                                for row in ledger.store.events(sibling)))

    def test_legacy_recovery_does_not_clear_real_unknown_or_other_block(self):
        for kind in ('unknown', 'other'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                campaign, ledger, registry, _ = self.released_fixture(root)
                if kind == 'unknown':
                    sibling = ledger.enqueue({'sample_id': 'new', 'arm': 'native', 'repeat': 0})
                    ledger.claim(sibling, 'test')
                    ledger.reserve_model(sibling, 'test', 'model:0', {'agent_calls': 1, 'usd_micros': 100})
                    ledger.block('The original campaign has unresolved accounting')
                    with self.assertRaises(NeedsReview):
                        accounting.clear_transient_legacy_hold_check(campaign, registry, root/'spool')
                else:
                    ledger.block('Returned model identity differs from the frozen service')
                    self.assertIsNone(accounting.clear_transient_legacy_hold_check(campaign, registry, root/'spool'))
                self.assertTrue(ledger.blocked())

    def test_suite_recovery_binds_control_and_node_receipts_and_preserves_other_holds(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign, ledger, original = self.fixture(root)
            request, exact = self.error_receipt(campaign, original)
            suite_root, spool, alloc = root / 'suite', root / 'spool', root / 'allocation'
            suite = {'campaigns': [{'path': str(campaign), 'identity': ledger.campaign}]}
            write_json(suite_root / 'suite.json', suite)
            write_json(suite_root / 'identity.json', {'suite_sha256': digest(suite)})
            relay_policy = {'api_cap_usd_micros': 10_000_000, 'deadline_epoch': ledger.config['deadline_epoch']}
            write_json(spool / 'policy.json', relay_policy)
            approval = {'schema': 'avb.terminal-error-policy.v1', 'approved_by': 'operator',
                'authorization_reference': 'Explicit engineering-only policy', 'relay_policy_sha256': digest(relay_policy),
                'suite_sha256': digest(suite), 'campaigns': [{'campaign': ledger.campaign, 'locked_sha256': exact['locked_sha256']}],
                'api_cap_usd_micros': 10_000_000, 'total_allocation_usd_micros': 20_000_000,
                'deadline_epoch': relay_policy['deadline_epoch'], 'maximum_closed_server_errors': 3,
                'pause_at_consecutive_server_errors': 2, 'permanent_no_repost': True,
                'charge_full_reservation': True, 'provider_actual_known': False, 'record_failed_trial': True}
            write_json(alloc / 'allocation.json', {'plan': {'api_cap_usd': 20}})
            write_json(alloc / 'registry.json', {'campaigns': {ledger.campaign: {'locked_sha256': digest(load_json(campaign / 'locked.json'))}}})
            original_hold = allocation.hold(alloc, 'Original missing usage', {'campaign': ledger.campaign, 'attempt_id': exact['attempt_id']})
            other = allocation.hold(alloc, 'Unrelated issue', {'campaign': 'other'})
            wire = spool / exact['request_id']
            record = {'kind': 'model', 'request_id': exact['request_id']}
            write_json(wire / 'request.json', record)
            write_json(wire / 'response.json', load_json(request / 'response.json'))
            receipt = {'request_sha256': digest(record), 'response_sha256': file_hash(wire / 'response.json'),
                       'received_epoch': 1, 'accounting': None}
            write_json(wire / 'response-receipt.json', receipt)
            resolution = {'schema': 'avb.control-terminal-error.v1', 'policy_sha256': digest(approval),
                'suite_sha256': digest(suite), 'request_id': exact['request_id'], 'request_sha256': digest(record),
                'control_receipt_sha256': file_hash(wire / 'response-receipt.json'),
                'response_sha256': receipt['response_sha256'], 'provider_actual_known': False,
                'permanent_no_repost': True, 'budget_charge_usd_micros': exact['reserve_usd_micros']}
            write_json(wire / 'terminal-error-resolution.json', resolution)
            result = recover_suite_errors(suite_root, spool, alloc, approval)
            self.assertEqual(len(result['closed']), 1)
            self.assertEqual(result['remaining_holds'], [other['hold_sha256']])
            self.assertEqual(ledger.summary()['states'], {'failed': 1})
            self.assertEqual(ledger.summary()['usage']['usd_micros'], exact['reserve_usd_micros'])
            self.assertTrue((alloc / 'execution-holds' / (original_hold['hold_sha256'] + '.json')).exists())
            repeated = recover_suite_errors(suite_root, spool, alloc, approval)
            self.assertEqual(repeated['closed'], [])
            self.assertEqual(repeated['new_model_requests'], 0)
            with self.assertRaises(Invalid):
                recover_suite_errors(suite_root, spool, alloc, {**approval, 'api_cap_usd_micros': 11_000_000})

    def unexecuted_sibling(self, campaign, ledger):
        job = ledger.enqueue({'sample_id': 'sibling', 'arm': 'one_pass', 'repeat': 0})
        # The fixture represents a reply already returned before the sibling's
        # server error blocked code execution.
        with ledger.store.tx() as connection:
            connection.execute('UPDATE batches SET blocked=0 WHERE id=?', (ledger.campaign,))
        ledger.claim(job, 'test')
        attempt = ledger.reserve_model(job, 'test', 'model:0', {'agent_calls': 1, 'usd_micros': 100})
        ledger.complete_model(attempt, {'response_saved': True}, {'agent_calls': 1, 'usd_micros': 50})
        request = campaign / 'trials' / job / 'requests/0000'
        write_json(request / 'request.json', {'model': 'test'})
        write_json(request / 'response.json', {'model': 'test', 'usage': {'input_tokens': 1, 'output_tokens': 1}})
        write_json(request / 'receipt.json', {'http_status': 200, 'synthetic': False, 'attempt_id': attempt['id'],
            'response_sha256': file_hash(request / 'response.json'), 'request_sha256': digest({'model': 'test'})})
        ledger.operation(job, 'call:0', digest('original-call'))
        ledger.operation(job, 'execute:1', digest('original-program'))
        ledger.finish(job, 'test', 'failed', detail='needs_review: Campaign is blocked')
        ledger.block('Accounting: sibling response has no usage')
        return job

    def test_resume_saved_sibling_keeps_original_clock_and_does_not_reopen_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, ledger, original = self.fixture(Path(temporary))
            _, approval = self.error_receipt(campaign, original)
            sibling = self.unexecuted_sibling(campaign, ledger)
            started = ledger.row(sibling)['started']
            result = accounting.settle_terminal_error(campaign, approval)
            before = ledger.summary()['usage']
            resumed = accounting.resume_unexecuted_one_pass(campaign, sibling, result)
            self.assertEqual(resumed, accounting.resume_unexecuted_one_pass(campaign, sibling, result))
            self.assertEqual(ledger.row(sibling)['state'], 'queued')
            self.assertEqual(ledger.row(sibling)['started'], started)
            self.assertEqual(ledger.row(approval['job'])['state'], 'failed')
            self.assertEqual(ledger.summary()['usage'], before)
            self.assertFalse(resumed['deadline_extended'])

    def test_resume_rejects_executed_expired_or_format_failure(self):
        for condition in ('executed', 'expired', 'format'):
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as temporary:
                campaign, ledger, original = self.fixture(Path(temporary))
                _, approval = self.error_receipt(campaign, original)
                sibling = self.unexecuted_sibling(campaign, ledger)
                result = accounting.settle_terminal_error(campaign, approval)
                if condition == 'executed':
                    write_json(campaign / 'trials' / sibling / 'code-executions/test/request.json', {'started': True})
                else:
                    with ledger.store.tx() as connection:
                        if condition == 'expired':
                            connection.execute('UPDATE jobs SET started=0 WHERE id=?', (sibling,))
                        else:
                            connection.execute("UPDATE jobs SET detail='Invalid model output' WHERE id=?", (sibling,))
                with self.assertRaises(NeedsReview):
                    accounting.resume_unexecuted_one_pass(campaign, sibling, result)
                self.assertEqual(ledger.row(sibling)['state'], 'failed')

    def fixture(self, root):
        config = demo_config(arms=['one_pass'])
        config['limits'].update(campaign_usd_micros=10_000_000, episode_usd_micros=10_000_000)
        campaign = root / 'campaign'
        config['planned_trials'] = 1
        ledger = Ledger(campaign, config, digest('accounting-unit-fixture'))
        definition = {'sample_id': 'fixture', 'arm': 'one_pass', 'repeat': 0}
        job = ledger.enqueue(definition)
        locked = {'campaign': ledger.campaign, 'config': config, 'trials': [definition]}
        write_json(campaign / 'locked.json', locked)
        opener = patch('agent_video_bench.campaign.open_campaign', return_value=(locked, ledger, {}))
        opener.start(); self.addCleanup(opener.stop)
        recovery_opener = patch('agent_video_bench.accounting_recovery.open_campaign', return_value=(locked, ledger, {}))
        recovery_opener.start(); self.addCleanup(recovery_opener.stop)
        ledger.claim(job, 'test')
        attempt = ledger.reserve_model(job, 'test', 'model:0', {'agent_calls': 1, 'usd_micros': 1_552_406})
        request_id = digest('unique-original-request')
        request = campaign / 'trials' / job / 'requests/0000'
        write_json(request / 'request.json', {'model': 'engineering-fixture'})
        write_json(request / 'transport-request.json', {'request_id': request_id, 'request_sha256': digest({'model': 'engineering-fixture'})})
        ledger.uncertain(attempt, 'Accounting: response lost in engineering fixture')
        approval = {'schema': 'avb.lost-response-approval.v1', 'approved_by': 'operator',
                    'authorization_reference': 'Explicit zero-service test approval',
                    'campaign': ledger.campaign, 'locked_sha256': file_hash(campaign / 'locked.json'),
                    'job': job, 'attempt_id': attempt['id'], 'op_key': 'model:0', 'request_id': request_id,
                    'reserve_usd_micros': 1_552_406, 'permanent_no_repost': True,
                    'charge_full_reservation': True, 'provider_actual_known': False, 'record_failed_trial': True}
        return campaign, ledger, approval

    def test_cost_and_failure_retained_idempotence_and_no_reopen(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, ledger, approval = self.fixture(Path(temporary))
            before = ledger.summary()['usage']
            result = accounting.abandon_response(campaign, approval)
            self.assertEqual(accounting.abandon_response(campaign, approval), result)
            self.assertEqual(ledger.summary()['usage'], before)
            self.assertEqual(ledger.summary()['states'], {'failed': 1})
            self.assertEqual(ledger.summary()['unresolved_requests'], 0)
            self.assertFalse(ledger.blocked())
            attempt = ledger.attempt(approval['job'], 'model:0')
            self.assertIsNone(attempt['actual'])
            self.assertFalse(ledger.claim(approval['job'], 'replay'))
            with self.assertRaises(Invalid):
                ledger.uncertain(attempt, 'Accounting: must not reopen')
            self.assertEqual(accounting.abandonment_summary(ledger)['conservative_usd_micros'], 1_552_406)
            prediction = seal(campaign)
            self.assertEqual(prediction['planned_trials'], 1)
            self.assertIsNone(prediction['members'][0]['submission'])
            events = ledger.store.events(approval['job'])
            self.assertEqual(sum(x['kind'] == 'response_abandoned_by_owner' for x in events), 1)
            self.assertTrue(any(x['kind'] == 'uncertain' for x in events))

    def test_missing_approval_identity_or_changed_amount_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, ledger, approval = self.fixture(Path(temporary))
            for change in ({'approved_by': ''}, {'permanent_no_repost': False},
                           {'provider_actual_known': True}, {'reserve_usd_micros': 0},
                           {'request_id': 'a' * 64}, {'campaign': 'wrong'}):
                with self.subTest(change=change), self.assertRaises(Invalid):
                    accounting.abandon_response(campaign, {**approval, **change})
            self.assertEqual(ledger.summary()['unresolved_requests'], 1)
            request = campaign / 'trials' / approval['job'] / 'requests/0000'
            write_json(request / 'response.json', {'real_durable_receipt': 'must reconcile'})
            with self.assertRaises(NeedsReview):
                accounting.abandon_response(campaign, approval)

    def test_global_hold_release_requires_retained_charge_and_keeps_other_hold(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign, ledger, approval = self.fixture(root)
            registry = root / 'allocation'
            locked = load_json(campaign / 'locked.json')
            write_json(registry / 'registry.json', {'campaigns': {ledger.campaign: {'locked_sha256': digest(locked)}}})
            original = allocation.hold(registry, 'Unknown original response', {'campaign': ledger.campaign,
                'attempt_id': approval['attempt_id'], 'request_id': approval['request_id']})
            other = allocation.hold(registry, 'Unrelated issue', {'campaign': 'other'})
            result = accounting.abandon_response(campaign, approval)
            release = accounting.release_abandonment_hold(registry, campaign, original['hold_sha256'], result)
            self.assertEqual(release['remaining_holds'], [other['hold_sha256']])
            self.assertTrue((registry / 'execution-holds' / (original['hold_sha256'] + '.json')).is_file())
            with self.assertRaises(NeedsReview):
                allocation.check_execution_holds(registry)
            with ledger.store.tx() as connection:
                connection.execute('UPDATE attempts SET actual=? WHERE id=?', (json.dumps({'usd_micros': 0}), approval['attempt_id']))
            with self.assertRaises(Invalid):
                allocation.execution_holds(registry)

    def error_receipt(self, campaign, approval, status=503, response=None):
        request = campaign / 'trials' / approval['job'] / 'requests/0000'
        write_json(request / 'response.json', response if response is not None else
                   {'error': {'type': 'server_error', 'code': 'service_unavailable'}})
        write_json(request / 'receipt.json', {'schema': 'avb.provider-receipt.v1',
            'attempt_id': approval['attempt_id'], 'synthetic': False, 'http_status': status,
            'request_sha256': load_json(request / 'transport-request.json')['request_sha256'],
            'response_sha256': file_hash(request / 'response.json')})
        return request, {**approval, 'schema': 'avb.terminal-error-approval.v1', 'http_status': status,
                         'response_sha256': file_hash(request / 'response.json'),
                         'receipt_sha256': file_hash(request / 'receipt.json')}

    def test_received_error_retains_original_bytes_full_charge_and_no_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, ledger, old_approval = self.fixture(Path(temporary))
            request, approval = self.error_receipt(campaign, old_approval)
            before = {name: (request / name).read_bytes() for name in ['response.json', 'receipt.json']}
            with self.assertRaises(Invalid):
                accounting.settle_terminal_error(campaign, old_approval)
            result = accounting.settle_terminal_error(campaign, approval)
            self.assertEqual(accounting.settle_terminal_error(campaign, approval), result)
            self.assertTrue(result['response_recovered'])
            self.assertFalse(result['provider_actual_known'])
            self.assertEqual(result['terminal_error']['http_status'], 503)
            self.assertIsNone(ledger.attempt(approval['job'], 'model:0')['actual'])
            self.assertEqual(ledger.summary()['usage']['usd_micros'], approval['reserve_usd_micros'])
            self.assertEqual(ledger.summary()['states'], {'failed': 1})
            self.assertFalse(ledger.claim(approval['job'], 'repost'))
            self.assertEqual(before, {name: (request / name).read_bytes() for name in before})
            write_json(request / 'response.json', {'error': {'code': 'changed'}})
            with self.assertRaises(NeedsReview):
                accounting.abandonment_summary(ledger)

    def test_success_usage_or_changed_server_receipt_cannot_be_discarded(self):
        for status, body in [(200, {'output': ['must retain']}),
                             (503, {'error': {'code': 'server_error'}, 'usage': {'input_tokens': 1}}),
                             (429, {'error': {'code': 'rate_limit'}})]:
            with self.subTest(status=status, body=body), tempfile.TemporaryDirectory() as temporary:
                campaign, ledger, old_approval = self.fixture(Path(temporary))
                request, approval = self.error_receipt(campaign, old_approval, status, body)
                with self.assertRaises(NeedsReview):
                    accounting.settle_terminal_error(campaign, approval)
                self.assertEqual(ledger.summary()['unresolved_requests'], 1)
        with tempfile.TemporaryDirectory() as temporary:
            campaign, ledger, old_approval = self.fixture(Path(temporary))
            request, approval = self.error_receipt(campaign, old_approval)
            with self.assertRaises(NeedsReview):
                accounting.settle_terminal_error(campaign, {**approval, 'receipt_sha256': '0' * 64})
            self.assertEqual(ledger.summary()['unresolved_requests'], 1)


if __name__ == '__main__':
    unittest.main()
