"""Delegated operations recovery for a finite, explicitly registered suite.

HTTP is never retried. Complete replies use ordinary receipt accounting. A
proved terminated, unreturned request may retain its entire reserve and fail
permanently, allowing the untouched queue to continue without a new approval.
"""
from __future__ import annotations

import json
from pathlib import Path

from .common import Invalid, NeedsReview, digest, file_hash, identifier, load_json, write_json


def validate_policy(policy, relay_policy):
    if (policy.get('schema') != 'avb.delegated-operations-policy.v1'
            or policy.get('approved_by') != 'operator' or not policy.get('authorization_reference')
            or policy.get('relay_policy_sha256') != digest(relay_policy)
            or policy.get('api_cap_usd_micros') != relay_policy['api_cap_usd_micros']
            or policy.get('deadline_epoch') != relay_policy['deadline_epoch']
            or policy.get('maximum_model_requests') != relay_policy['maximum_model_requests']
            or policy.get('permanent_no_repost') is not True
            or policy.get('charge_full_reservation') is not True
            or policy.get('record_failed_trial') is not True
            or policy.get('provider_actual_known') is not False):
        raise Invalid('Delegated recovery must retain the exact finite request scope')
    identifier(policy.get('suite_sha256'), 'delegated suite')
    campaigns = policy.get('campaigns')
    if (not isinstance(campaigns, list) or not campaigns
            or len({row.get('campaign') for row in campaigns}) != len(campaigns)):
        raise Invalid('Delegated recovery needs distinct frozen campaigns')
    for row in campaigns:
        if set(row) != {'campaign','locked_sha256'}:
            raise Invalid('Delegated recovery needs exact campaign and locked identities')
        for value in row.values():identifier(value, 'delegated campaign identity')
    return policy


def control_candidates(root, policy):
    """Propose zero-network closures only after all HTTP workers have ended."""
    from .control_accounting import terminated_transport_evidence
    root = Path(root)
    validate_policy(policy, load_json(root/'policy.json'))
    state = load_json(root/'state.json')
    if any(r['state'] == 'inflight' for r in state['requests'].values()):
        return []
    candidates = []
    for key, row in state['requests'].items():
        if row['kind'] != 'model' or row['state'] != 'uncertain':
            continue
        directory = root/key
        if not (directory/'http/transport.json').exists():
            continue
        try:
            evidence = terminated_transport_evidence(root, key)
        except NeedsReview:
            continue  # Complete/partial replies with a provider ID need normal recovery.
        candidates.append({'request_id':key, 'policy_sha256':digest(policy), **evidence})
    return candidates


def recover_terminated_requests(suite_root, spool_root, allocation_root, policy, candidates):
    """Resolve exact original node attempts; retain unrelated holds and clocks."""
    from .accounting import abandon_response, abandonment_summary, release_abandonment_hold
    from .allocation import execution_holds
    from .campaign import open_campaign
    suite_root, spool, allocation = map(Path, (suite_root, spool_root, allocation_root))
    relay_policy = load_json(spool/'policy.json')
    validate_policy(policy, relay_policy)
    suite = load_json(suite_root/'suite.json')
    if (digest(suite) != policy['suite_sha256']
            or load_json(suite_root/'identity.json')['suite_sha256'] != digest(suite)):
        raise Invalid('Delegated recovery belongs to a different frozen suite')
    roots = [(Path(r['path']), load_json(Path(r['path'])/'locked.json')) for r in suite['campaigns']]
    bindings = [{'campaign':v['campaign'],'locked_sha256':file_hash(p/'locked.json')} for p,v in roots]
    if sorted(bindings,key=lambda r:r['campaign']) != sorted(policy['campaigns'],key=lambda r:r['campaign']):
        raise Invalid('Delegated recovery does not bind every original campaign')
    if (not isinstance(candidates,list) or len(candidates)>policy['maximum_model_requests']
            or len({r['request_id'] for r in candidates})!=len(candidates)):
        raise Invalid('Invalid original terminated-request inventory')
    requested={r['request_id']:r for r in candidates}
    found=set();resolutions=[];pending=[]
    for root,locked in roots:
        _,ledger,_=open_campaign(root,validate_runtime=False,load_samples=False)
        for job in ledger.store.jobs(ledger.campaign):
            for attempt in ledger.store.attempts(job['id']):
                if attempt['kind']!='model':continue
                directory=root/'trials'/job['id']/'requests'/f"{int(attempt['op_key'].split(':')[1]):04d}"
                if not (directory/'transport-request.json').exists():continue
                binding=load_json(directory/'transport-request.json');key=binding['request_id']
                if key not in requested:continue
                if key in found:raise Invalid('Original request was assigned to more than one attempt')
                found.add(key);candidate=requested[key];wire=load_json(spool/key/'request.json')
                reserve=json.loads(attempt['reserve'])['usd_micros']
                payload=load_json(directory/'request.json',max_bytes=64_000_000)
                expected_id=digest({'campaign':ledger.campaign,'job':job['id'],
                    'step':attempt['op_key'],'request_sha256':digest(payload)})
                if (candidate['policy_sha256']!=digest(policy) or wire.get('kind')!='model'
                        or candidate['request_sha256']!=digest(wire)
                        or wire['policy_sha256']!=digest(relay_policy)
                        or key!=expected_id or binding['request_sha256']!=digest(payload)
                        or candidate['budget_charge_usd_micros']!=reserve
                        or any(candidate.get(k) is not True for k in ['permanent_no_repost','record_failed_trial'])
                        or candidate.get('provider_actual_known') is not False):
                    raise Invalid('Control and node original request evidence differ')
                identifier(candidate.get('transport_sha256'),'terminated transport evidence')
                if any((spool/key/name).exists() for name in ['response.json','response-receipt.json']):
                    raise NeedsReview('Original reply arrived before node closure; reconcile it')
                exact={'schema':'avb.lost-response-approval.v1','approved_by':policy['approved_by'],
                    'authorization_reference':policy['authorization_reference'],
                    'delegated_policy_sha256':digest(policy),'terminated_transport_sha256':candidate['transport_sha256'],
                    'campaign':ledger.campaign,'locked_sha256':file_hash(root/'locked.json'),
                    'attempt_id':attempt['id'],'job':job['id'],'op_key':attempt['op_key'],'request_id':key,
                    'reserve_usd_micros':reserve,'permanent_no_repost':True,'charge_full_reservation':True,
                    'provider_actual_known':False,'record_failed_trial':True}
                if attempt['state']=='inflight':
                    pending.append({'request_id':key,'reason':'original node controller still owns the attempt'})
                    continue
                try:
                    resolution=abandon_response(root,exact)
                except NeedsReview:
                    pending.append({'request_id':key,'reason':'original node controller or another hold remains'})
                    continue
                resolutions.append({'approval':exact,'resolution':resolution})
        if ledger.blocked() or ledger.summary()['unresolved_requests']:continue
        for resolution in abandonment_summary(ledger)['records']:
            for key,held in execution_holds(allocation).items():
                e=held['evidence']
                if (e.get('campaign')==ledger.campaign
                        and (e.get('attempt_id')==resolution['attempt_id'] or e.get('request_id')==resolution['request_id'])):
                    release_abandonment_hold(allocation,root,key,resolution)
    if found!=set(requested):raise Invalid('A proposed closure has no registered original attempt')
    result={'schema':'avb.delegated-recovery-result.v1','policy_sha256':digest(policy),
        'suite_sha256':digest(suite),'resolutions':resolutions,'pending':pending,
        'remaining_holds':sorted(execution_holds(allocation)),
        'new_model_requests':0,'new_expert_forwards':0,'failed_trials_requeued':0}
    write_json(suite_root/'delegated-recovery'/(digest(result)+'.json'),result,immutable=True)
    return result
