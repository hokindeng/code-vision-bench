"""Complete fixed development inputs; score only after a global prediction seal.

No model retry, input replacement, inferred success or formal dispatch exists here.
"""
import argparse
import asyncio
import copy
import os
import re
from pathlib import Path
import time

from .campaign import controller_lock, open_campaign, prepare, seal
from .common import Invalid, digest, file_hash, load_json, source_revision, write_json
from .manifest import Sample
from .runner import run_async
from .run_native_pilot import configure_transport


def validate_matrix(matrix):
    if (matrix.get('schema') != 'avb.native-qualification.v1'
            or matrix.get('formal_enabled') is not False
            or matrix.get('api_concurrency') != 1
            or matrix.get('source_revision') != source_revision()
            or set(matrix['nodes']) != {'01', '02', '03'}):
        raise Invalid('Exact native development qualification matrix required')
    members = [m for pairs in matrix['nodes'].values() for p in pairs for m in p['members']]
    if len(members) != 12 or len({m['sha256'] for m in members}) != 12:
        raise Invalid('All original twelve distinct development inputs are required')
    from collections import Counter
    if Counter(m['task'] for m in members) != {t: 2 for t in ['V01','V02','V04','V06','V08','V09']}:
        raise Invalid('The fixed six-protocol denominator changed')
    if (matrix['episode_usd_micros'] * len(members) + matrix['prior_native_cost_usd_micros']
            > matrix['development_operations_cap_usd_micros']):
        raise Invalid('New commitments and retained native costs exceed the finite allocation')
    return members


def prepare_node(root, matrix, node):
    validate_matrix(matrix)
    root = Path(root).resolve()
    policy = copy.deepcopy(matrix['policy'])
    policy['api_cap_usd_micros'] = sum(len(p['members']) for p in matrix['nodes'][node]) * matrix['episode_usd_micros']
    policy['maximum_model_requests'] = sum(len(p['members']) for p in matrix['nodes'][node]) * matrix['max_requests_per_episode']
    write_json(root/'matrix.json', matrix, immutable=True)
    write_json(root/'policy.json', policy, immutable=True)
    rows = []
    for pair in matrix['nodes'][node]:
        for member in pair['members']:
            sample = Sample(member['path'], verify_files=True)
            if sample.sha256 != member['sha256'] or len(sample.manifest['frames']) != member['frames']:
                raise Invalid('Original complete development input differs')
        c = copy.deepcopy(load_json(Path(pair['campaigns'][1]['path'])/'locked.json')['config'])
        c.update(name='native-qualification-'+node+'-'+pair['id'].lower(), mode='development',
            native_codex_workspace=True, deadline_epoch=matrix['deadline_epoch'], arms=['native'],
            authorization={'approved_by':'operator','reference':matrix['authorization_reference'],
                'api_usd_micros':matrix['episode_usd_micros']*len(pair['members'])})
        c['limits'].update(campaign_usd_micros=c['authorization']['api_usd_micros'],
            episode_usd_micros=matrix['episode_usd_micros'],
            max_requests_per_episode=matrix['max_requests_per_episode'], api_concurrency=1, cpu_concurrency=2,
            request_input_token_limit=policy['input_token_limit'],
            request_output_token_limit=policy['output_token_limit'],
            max_images_per_request=policy['max_images_per_request'],
            max_image_presentations=policy['max_images_per_request']*matrix['max_requests_per_episode'],
            max_observed_frames=max(m['frames'] for m in pair['members']),
            episode_wall_seconds=3600, code_wall_seconds=3600, controller_min_free_bytes=20*2**30)
        # This metadata bound is not a cap on native filesystem frame processing.
        c['limits']['max_observed_frames']=max(c['limits']['max_observed_frames'],policy['max_images_per_request'])
        c['provider']['relay_policy_sha256']=digest(policy)
        path=root/'campaigns'/pair['id']
        locked=prepare(path,c,[m['path'] for m in pair['members']])
        rows.append({'name':pair['id'],'path':str(path),'identity':locked['campaign'],'original_pair':pair})
    plan={'schema':'avb.native-qualification-node.v1','node':node,'matrix_sha256':digest(matrix),
        'source_revision':source_revision(),'policy_sha256':digest(policy),'rows':rows,
        'api_concurrency':1,'formal_enabled':False,'deadline_epoch':matrix['deadline_epoch']}
    write_json(root/'plan.json',plan,immutable=True)
    return plan


def completion_gate(matrix, reports):
    """Terminal failures may be scored, but can never pass the completion gate."""
    members=validate_matrix(matrix)
    if set(reports)!=set(matrix['nodes']):
        return {'passed':False,'reason':'missing_node_reports','completed':0,'expected':12}
    observed=[];seals={}
    for node,report in reports.items():
        if report.get('matrix_sha256')!=digest(matrix) or report.get('scoring_executed') is not False:
            raise Invalid('Qualification reports must refer to this unscored matrix')
        expected={m['sha256'] for p in matrix['nodes'][node] for m in p['members']}
        if {j['sample_sha256'] for j in report['jobs']}!=expected or len(report['jobs'])!=len(expected):
            raise Invalid('Missing, duplicate or foreign qualification trial')
        if (len(report['seals'])!=len(matrix['nodes'][node])
                or {j['campaign'] for j in report['jobs']}!=set(report['seals'])
                or any(not re.fullmatch('[0-9a-f]{64}',v) for v in report['seals'].values())):
            raise Invalid('Complete original campaign seals required')
        observed.extend(report['jobs'])
        for key,value in report['seals'].items():
            if key in seals:raise Invalid('Duplicate campaign seal')
            seals[key]=value
    completed=sum(j['state']=='completed' and j['submission_verified'] is True for j in observed)
    return {'passed':completed==len(members),'completed':completed,'expected':len(members),
        'all_predictions_sealed':True,'matrix_sha256':digest(matrix),'seals':seals,
        'failure_denominator':len(members)-completed,'no_fallback_as_success':True}


async def predict(root):
    root=Path(root).resolve();matrix=load_json(root/'matrix.json');validate_matrix(matrix)
    plan=load_json(root/'plan.json')
    if plan['matrix_sha256']!=digest(matrix) or plan['source_revision']!=source_revision():
        raise Invalid('Node source or matrix changed')
    configure_transport(root,plan)
    status={'state':'running','phase':'prediction','stage':None}
    async def pulse():
        while True:
            write_json(root/'heartbeat.json',{**status,'epoch':time.time(),'pid':os.getpid()})
            await asyncio.sleep(3)
    with controller_lock(root/'execution-lock'):
        heartbeat=asyncio.create_task(pulse())
        try:
            jobs=[];seals={}
            for row in plan['rows']:
                status['stage']=row['name'];campaign=Path(row['path'])
                await run_async(campaign)
                locked,ledger,_=open_campaign(campaign,load_samples=False)
                if ledger.blocked() or ledger.summary()['unresolved_requests']:
                    raise Invalid('Original request requires reconciliation; never retry it')
                for job in ledger.store.jobs(ledger.campaign):
                    # Ledger definitions are public frozen task identities.
                    import json
                    definition=job['definition']
                    if isinstance(definition,str):definition=json.loads(definition)
                    trial=campaign/'trials'/job['id'];verified=False
                    if job['state']=='completed':
                        seal_value=load_json(trial/'submission-seal.json')
                        if seal_value['sample_sha256']!=definition['sample_sha256']:
                            raise Invalid('Submission belongs to a different input')
                        for name,metadata in seal_value['files'].items():
                            if file_hash(trial/'submission'/name)!=metadata['sha256']:
                                raise Invalid('Sealed prediction changed')
                        verified=True
                    jobs.append({'id':job['id'],'state':job['state'],'sample_sha256':definition['sample_sha256'],
                        'submission_verified':verified,'campaign':locked['campaign']})
                seal(campaign);seals[locked['campaign']]=file_hash(campaign/'prediction-seal.json')
                write_json(root/'prediction-status.json',{'jobs':jobs,'seals':seals,'epoch':time.time()})
            status.update(state='predictions_sealed_waiting_global_release',stage=None)
            result={**status,'jobs':jobs,'seals':seals,'matrix_sha256':digest(matrix),
                'scoring_executed':False,'formal_started':False,'epoch':time.time()}
            write_json(root/'predict-result.json',result,immutable=True)
            return result
        except BaseException as error:
            status.update(state='needs_review',error_type=type(error).__name__,error=str(error)[:1000])
            write_json(root/'failures'/f'{time.time_ns()}.json',status,immutable=True)
            raise
        finally:
            heartbeat.cancel()
            try:await heartbeat
            except asyncio.CancelledError:pass
            write_json(root/'heartbeat.json',{**status,'epoch':time.time(),'pid':os.getpid()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','predict']);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--matrix',type=Path);p.add_argument('--node');a=p.parse_args()
    result=prepare_node(a.root,load_json(a.matrix),a.node) if a.action=='prepare' else asyncio.run(predict(a.root))
    import json
    print(json.dumps(result))
