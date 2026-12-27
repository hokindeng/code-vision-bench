"""Delegated recovery retains failures/costs and cannot repeat HTTP or release other holds."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_video_bench import allocation
from agent_video_bench.autonomous_recovery import control_candidates, recover_terminated_requests
from agent_video_bench.common import Invalid, NeedsReview, canonical, digest, file_hash, load_json, write_json
from agent_video_bench.control_accounting import close_control_abandonment
import test_receipt_recovery as receipt_fixtures


class AutonomousRecoveryTests(unittest.TestCase):
    def fixture(self, root):
        campaign,spool,alloc,ledger,attempt,request,key,hold=receipt_fixtures.ReceiptRecoveryTests.fixture(self,root)
        relay_policy={'model':ledger.config['provider']['model'],'api_cap_usd_micros':10_000_000,
            'deadline_epoch':ledger.config['deadline_epoch'],'maximum_model_requests':13}
        ledger.config['provider']['relay_policy_sha256']=digest(relay_policy)
        locked=load_json(campaign/'locked.json');locked['config']=ledger.config
        write_json(campaign/'locked.json',locked)
        registry=load_json(alloc/'registry.json');registry['campaigns'][ledger.campaign]['locked_sha256']=digest(locked)
        write_json(alloc/'registry.json',registry);write_json(spool/'policy.json',relay_policy)
        wire=load_json(spool/key/'request.json');wire['policy_sha256']=digest(relay_policy)
        write_json(spool/key/'request.json',wire)
        suite={'campaigns':[{'path':str(campaign),'identity':ledger.campaign}]};suite_root=root/'suite'
        write_json(suite_root/'suite.json',suite);write_json(suite_root/'identity.json',{'suite_sha256':digest(suite)})
        policy={'schema':'avb.delegated-operations-policy.v1','approved_by':'operator',
            'authorization_reference':'Explicit synthetic delegation; no external requests',
            'relay_policy_sha256':digest(relay_policy),'suite_sha256':digest(suite),
            'campaigns':[{'campaign':ledger.campaign,'locked_sha256':file_hash(campaign/'locked.json')}],
            **{k:relay_policy[k] for k in ['api_cap_usd_micros','deadline_epoch','maximum_model_requests']},
            'permanent_no_repost':True,'charge_full_reservation':True,
            'provider_actual_known':False,'record_failed_trial':True}
        control=root/'control';write_json(control/'policy.json',relay_policy)
        write_json(control/key/'request.json',wire)
        (control/key/'body.json').write_bytes(canonical(load_json(request/'request.json')).encode())
        write_json(control/'state.json',{'requests':{key:{'kind':'model','state':'uncertain',
            'reserve':json.loads(attempt['reserve'])['usd_micros'],'request_sha256':digest(wire)}},
            'blocked':'HTTP outcome requires original receipt reconciliation'})
        write_json(control/key/'uncertain.json',{'request_id':key,'automatic_retry':False})
        http=control/key/'http';http.mkdir();(http/'headers.bin').write_bytes(b'')
        write_json(http/'intent.json',{'client_request_id':key,'body_sha256':wire['body_sha256']})
        write_json(http/'transport.json',{'client_request_id':key,'complete':False,'curl_exit_code':28,
            'started_epoch':1,'ended_epoch':2,'provider_request_id':None,
            'artifacts':{'headers':{'bytes':0,'sha256':file_hash(http/'headers.bin')}}})
        return control,suite_root,spool,alloc,policy,ledger,attempt,key,hold

    def test_original_closed_once_with_same_clock_cost_failure_and_unrelated_hold(self):
        with tempfile.TemporaryDirectory() as temporary:
            control,suite,spool,alloc,policy,ledger,attempt,key,old_hold=self.fixture(Path(temporary))
            other=allocation.hold(alloc,'Unrelated evidence failure',{'campaign':'another'})
            started=ledger.row(attempt['job'])['started'];before=ledger.summary()['usage']
            with patch('agent_video_bench.provider.deployment_request',side_effect=AssertionError('No HTTP')):
                candidates=control_candidates(control,policy);self.assertEqual(len(candidates),1)
                result=recover_terminated_requests(suite,spool,alloc,policy,candidates)
                self.assertEqual(result['remaining_holds'],[other['hold_sha256']])
                self.assertEqual(len(result['resolutions']),1)
                row=result['resolutions'][0];close_control_abandonment(control,row['approval'],row['resolution'])
                repeated=recover_terminated_requests(suite,spool,alloc,policy,candidates)
                self.assertEqual(repeated['resolutions'],result['resolutions'])
                self.assertEqual(control_candidates(control,policy),[])
            self.assertEqual(ledger.summary()['usage'],before)
            self.assertEqual(ledger.row(attempt['job'])['started'],started)
            self.assertEqual(ledger.row(attempt['job'])['state'],'failed')
            self.assertIsNone(ledger.attempt(attempt['job'],attempt['op_key'])['actual'])
            self.assertEqual(len(ledger.store.attempts(attempt['job'])),1)
            self.assertTrue((alloc/'execution-holds'/(old_hold+'.json')).exists())

    def test_changed_scope_or_reply_cannot_be_closed(self):
        for case in ['cap','campaign','reply','reserve']:
            with self.subTest(case=case),tempfile.TemporaryDirectory() as temporary:
                control,suite,spool,alloc,policy,ledger,attempt,key,hold=self.fixture(Path(temporary))
                candidates=control_candidates(control,policy)
                if case=='cap':policy['api_cap_usd_micros']+=1
                elif case=='campaign':policy['campaigns'][0]['locked_sha256']='0'*64
                elif case=='reply':write_json(spool/key/'response.json',{'original':'must be accounted'})
                else:candidates[0]['budget_charge_usd_micros']-=1
                with self.assertRaises((Invalid,NeedsReview)):
                    recover_terminated_requests(suite,spool,alloc,policy,candidates)
                self.assertEqual(ledger.attempt(attempt['job'],attempt['op_key'])['state'],'uncertain')
                self.assertIn(hold,allocation.execution_holds(alloc))

    def test_inflight_or_unfinished_transport_is_waited_for(self):
        for case in ['inflight','no_transport','complete','provider_id']:
            with self.subTest(case=case),tempfile.TemporaryDirectory() as temporary:
                control,_,_,_,policy,_,_,key,_=self.fixture(Path(temporary))
                transport=control/key/'http/transport.json'
                if case=='inflight':
                    state=load_json(control/'state.json');state['requests'][key]['state']='inflight'
                    write_json(control/'state.json',state)
                elif case=='no_transport':transport.unlink()
                else:
                    value=load_json(transport)
                    if case=='complete':value['complete']=True
                    else:value['provider_request_id']='original-provider-id'
                    write_json(transport,value)
                self.assertEqual(control_candidates(control,policy),[])


if __name__=='__main__':unittest.main()
