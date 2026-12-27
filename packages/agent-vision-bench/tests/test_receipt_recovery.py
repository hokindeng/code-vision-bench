"""A late authenticated reply must settle once, without a new paid request."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench import allocation
from agent_video_bench.common import Invalid, NeedsReview, canonical, digest, file_hash, load_json, write_json
from agent_video_bench.fixtures import demo_config
from agent_video_bench.ledger import Ledger
from agent_video_bench.provider import raw_usage
from agent_video_bench.receipt_recovery import recover_successful_receipts, recover_suite_receipts, release_successful_receipt_hold


class ReceiptRecoveryTests(unittest.TestCase):
    def fixture(self, root):
        config = demo_config(arms=['one_pass'])
        policy = {'model': 'test-authenticated-model'}
        config['provider'] = {'kind': 'responses', 'model': policy['model'],
            'accepted_returned_models': [policy['model']], 'relay_spool_env': 'AVB_TEST_LATE_SPOOL',
            'relay_policy_sha256': digest(policy)}
        config['limits'].update(campaign_usd_micros=10_000_000, episode_usd_micros=10_000_000)
        config['planned_trials'] = 1
        campaign, spool, alloc = root/'campaign', root/'spool', root/'allocation'
        ledger = Ledger(campaign, config, digest('late-reply-campaign'))
        definition = {'sample_id': 'test', 'arm': 'one_pass', 'repeat': 0}
        job = ledger.enqueue(definition)
        locked = {'campaign': ledger.campaign, 'config': config, 'trials': [definition]}
        write_json(campaign/'locked.json', locked)
        opener = patch('agent_video_bench.campaign.open_campaign', return_value=(locked, ledger, {}))
        opener.start(); self.addCleanup(opener.stop)
        ledger.claim(job, 'test')
        attempt = ledger.reserve_model(job, 'test', 'model:0', {'agent_calls': 1, 'input_tokens': 10000,
            'output_tokens': 24000, 'image_views': 0, 'usd_micros': 1_552_406})
        request = campaign/'trials'/job/'requests/0000'
        payload = {'model': policy['model'], 'input': [], 'max_output_tokens': 24000}
        request_id = digest({'campaign': ledger.campaign, 'job': job, 'step': 'model:0', 'request_sha256': digest(payload)})
        write_json(request/'request.json', payload)
        write_json(request/'transport-request.json', {'request_id': request_id, 'request_sha256': digest(payload)})
        write_json(spool/'policy.json', policy)
        wire = {'schema': 'avb.relay-request.v1', 'kind': 'model', 'request_id': request_id,
            'policy_sha256': digest(policy), 'body_sha256': hashlib.sha256(canonical(payload).encode()).hexdigest(),
            'body_bytes': len(canonical(payload).encode()), 'maximum_reply_bytes': 1_000_000}
        write_json(spool/request_id/'request.json', wire)
        ledger.uncertain(attempt, 'Accounting: relay response not yet delivered')
        write_json(alloc/'registry.json', {'campaigns': {ledger.campaign: {'locked_sha256': digest(locked)}}})
        held = allocation.hold(alloc, 'Original model request outcome unresolved; pause all allocation inference',
            {'campaign': ledger.campaign, 'attempt_id': attempt['id'], 'job': job})
        return campaign, spool, alloc, ledger, attempt, request, request_id, held['hold_sha256']

    def reply(self, spool, request_id, ledger, *, status=200, model=None):
        reply = {'id': 'original-paid-response', 'model': model or ledger.config['provider']['model'],
            'status': 'completed', 'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'done'}]}],
            'usage': {'input_tokens': 12, 'output_tokens': 24, 'total_tokens': 36}}
        if status != 200:
            reply = {'error': {'type': 'server_error'}}
        wire = spool/request_id
        write_json(wire/'response.json', reply)
        receipt = {'schema': 'avb.control-response.v1', 'request_id': request_id,
            'request_sha256': digest(load_json(wire/'request.json')), 'response_sha256': file_hash(wire/'response.json'),
            'http_status': status, 'started_epoch': 1, 'received_epoch': 2,
            'accounting': raw_usage(reply, ledger.config['pricing'], 0) if status == 200 else None}
        write_json(wire/'response-receipt.json', receipt)

    def test_late_success_releases_only_original_hold_once_and_keeps_clock(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, spool, alloc, ledger, attempt, _, request_id, key = self.fixture(Path(temporary))
            started = ledger.row(attempt['job'])['started']
            other = allocation.hold(alloc, 'Unrelated issue', {'campaign': 'another'})
            with patch('agent_video_bench.provider.deployment_request', side_effect=AssertionError('No HTTP')), \
                    patch.dict(os.environ, {'AVB_TEST_LATE_SPOOL': 'unchanged-original-environment'}):
                self.assertEqual(recover_successful_receipts(campaign, spool), [])
                self.assertEqual(ledger.summary()['unresolved_requests'], 1)
                self.reply(spool, request_id, ledger)
                self.assertEqual(len(recover_successful_receipts(campaign, spool)), 1)
                self.assertEqual(os.environ['AVB_TEST_LATE_SPOOL'], 'unchanged-original-environment')
                receipt = release_successful_receipt_hold(alloc, campaign, spool, key)
                self.assertEqual(receipt, release_successful_receipt_hold(alloc, campaign, spool, key))
                self.assertEqual(recover_successful_receipts(campaign, spool), [])
            self.assertEqual(set(allocation.execution_holds(alloc)), {other['hold_sha256']})
            self.assertTrue((alloc/'execution-holds'/(key+'.json')).is_file())
            self.assertEqual(ledger.row(attempt['job'])['state'], 'queued')
            self.assertEqual(ledger.row(attempt['job'])['started'], started)
            self.assertEqual(len(ledger.store.attempts(attempt['job'])), 1)
            self.assertEqual(ledger.summary()['usage']['agent_calls'], 1)
            with ledger.store.tx() as connection:
                connection.execute('UPDATE attempts SET actual=? WHERE id=?', ('{"usd_micros":0}', attempt['id']))
            with self.assertRaises(Invalid):
                allocation.execution_holds(alloc)

    def test_missing_or_incomplete_reply_cannot_release_hold(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, spool, alloc, ledger, _, _, _, key = self.fixture(Path(temporary))
            self.assertEqual(recover_successful_receipts(campaign, spool), [])
            with self.assertRaises(NeedsReview):
                release_successful_receipt_hold(alloc, campaign, spool, key)
            self.assertEqual(ledger.summary()['unresolved_requests'], 1)

    def test_error_delivered_but_never_abandoned_without_policy(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, spool, alloc, ledger, _, request, request_id, key = self.fixture(Path(temporary))
            self.reply(spool, request_id, ledger, status=503)
            self.assertEqual(recover_successful_receipts(campaign, spool), [])
            self.assertEqual(load_json(request/'receipt.json')['http_status'], 503)
            self.assertEqual(ledger.summary()['unresolved_requests'], 1)
            self.assertIn(key, allocation.execution_holds(alloc))

    def test_changed_request_response_or_returned_model_is_rejected(self):
        for change in ['response', 'request', 'model']:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                campaign, spool, alloc, ledger, _, request, request_id, key = self.fixture(Path(temporary))
                self.reply(spool, request_id, ledger, model='unapproved' if change == 'model' else None)
                if change == 'response':
                    write_json(spool/request_id/'response.json', {'changed': True})
                elif change == 'request':
                    write_json(request/'request.json', {'model': 'different'})
                with self.assertRaises(Invalid):
                    recover_successful_receipts(campaign, spool)
                self.assertEqual(ledger.summary()['unresolved_requests'], 1)
                self.assertIn(key, allocation.execution_holds(alloc))

    def test_success_does_not_release_other_stop_reason(self):
        with tempfile.TemporaryDirectory() as temporary:
            campaign, spool, alloc, ledger, attempt, _, request_id, _ = self.fixture(Path(temporary))
            self.reply(spool, request_id, ledger)
            recover_successful_receipts(campaign, spool)
            other = allocation.hold(alloc, 'Stop for different reason',
                {'campaign': ledger.campaign, 'attempt_id': attempt['id'], 'job': attempt['job']})
            with self.assertRaises(Invalid):
                release_successful_receipt_hold(alloc, campaign, spool, other['hold_sha256'])

    def test_generic_suite_recovers_success_but_preserves_unapproved_server_error(self):
        for status in [200,503]:
            with self.subTest(status=status),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary)
                campaign,spool,alloc,ledger,_,_,request_id,key=self.fixture(root)
                suite={'campaigns':[{'path':str(campaign),'identity':ledger.campaign}]}
                write_json(root/'suite/suite.json',suite)
                write_json(root/'suite/identity.json',{'suite_sha256':digest(suite)})
                self.reply(spool,request_id,ledger,status=status)
                result=recover_suite_receipts(root/'suite',spool,alloc)
                self.assertEqual(result['new_model_requests'],0)
                self.assertEqual(result['remaining_holds'],[] if status==200 else [key])
                self.assertEqual(len(result['pending']),0 if status==200 else 1)


if __name__ == '__main__':
    unittest.main()
