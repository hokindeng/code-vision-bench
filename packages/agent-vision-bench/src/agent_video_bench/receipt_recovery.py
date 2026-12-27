"""Reconcile already returned relay replies without issuing HTTP or inference.

The original request, response, reservation and episode clock are authoritative.
Only the hold for that exact accounted request can be released. Server errors
without usage remain subject to their separate owner-approved error policy.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from .common import Invalid, NeedsReview, canonical, digest, file_hash, load_json, write_json


def recover_suite_receipts(suite_root, spool_root, allocation_root):
    """General late-success recovery, with no server-error abandonment policy."""
    from .allocation import execution_holds
    from .campaign import open_campaign

    suite_root = Path(suite_root)
    suite = load_json(suite_root/'suite.json')
    if load_json(suite_root/'identity.json')['suite_sha256'] != digest(suite):
        raise Invalid('Original suite identity changed during receipt recovery')
    result = {'schema': 'avb.suite-receipt-recovery.v1', 'suite_sha256': digest(suite),
              'recovered_receipts': [], 'released_holds': [], 'pending': [],
              'new_model_requests': 0, 'new_expert_forwards': 0}
    for row in suite['campaigns']:
        root = Path(row['path'])
        locked, ledger, _ = open_campaign(root, validate_runtime=False, load_samples=False)
        if locked['campaign'] != row['identity']:
            raise Invalid('Original suite campaign identity changed')
        result['recovered_receipts'].extend(recover_successful_receipts(root, spool_root))
        for job in ledger.store.jobs(ledger.campaign):
            for attempt in ledger.store.attempts(job['id']):
                if attempt['kind'] == 'model' and attempt['state'] in {'uncertain', 'inflight'}:
                    result['pending'].append({'campaign': ledger.campaign, 'attempt_id': attempt['id']})
        if ledger.blocked() or ledger.summary()['unresolved_requests']:
            continue
        for key, held in execution_holds(allocation_root).items():
            evidence = held['evidence']
            if evidence.get('campaign') != ledger.campaign or not evidence.get('job'):
                continue
            if any(a['id'] == evidence.get('attempt_id') and a['state'] == 'done'
                   for a in ledger.store.attempts(evidence['job'])):
                release_successful_receipt_hold(allocation_root, root, spool_root, key)
                result['released_holds'].append(key)
    result['remaining_holds'] = sorted(execution_holds(allocation_root))
    write_json(suite_root/'receipt-recovery'/('receipt-'+digest(result)+'.json'), result, immutable=True)
    return result


def recover_successful_receipts(campaign_root, spool_root):
    from .campaign import controller_lock, open_campaign
    from .provider import settle_receipt
    from .relay import recover_provider_receipt, response

    root, spool = Path(campaign_root), Path(spool_root)
    recovered = []
    with controller_lock(root):
        _, ledger, _ = open_campaign(root, validate_runtime=False, load_samples=False)
        variable = ledger.config['provider'].get('relay_spool_env')
        if not variable:
            return recovered
        previous = os.environ.get(variable)
        os.environ[variable] = str(spool)
        try:
            for job in ledger.store.jobs(ledger.campaign):
                for attempt in ledger.store.attempts(job['id']):
                    if attempt['kind'] != 'model' or attempt['state'] not in {'inflight', 'uncertain'}:
                        continue
                    request = root / 'trials' / job['id'] / 'requests' / f"{int(attempt['op_key'].split(':')[1]):04d}"
                    binding = load_json(request / 'transport-request.json')
                    returned = response(spool, binding['request_id'])
                    if returned is None:
                        continue
                    # A late complete error may also be delivered, but this
                    # helper can never invent its usage or abandon it.
                    if not (request / 'receipt.json').exists():
                        recover_provider_receipt(ledger, request, attempt)
                    transport, _ = returned
                    if transport.get('http_status') != 200 or transport.get('accounting') is None:
                        continue
                    evidence = _reply_evidence(ledger, attempt, spool, require_settled=False)
                    settle_receipt(ledger, attempt, request)
                    recovered.append(evidence)
            ledger.release_recovered_jobs()
        finally:
            if previous is None:
                os.environ.pop(variable, None)
            else:
                os.environ[variable] = previous
    return recovered


def _reply_evidence(ledger, attempt, spool, *, require_settled=True):
    from .provider import raw_usage
    from .relay import response

    request = ledger.root / 'trials' / attempt['job'] / 'requests' / f"{int(attempt['op_key'].split(':')[1]):04d}"
    binding = load_json(request / 'transport-request.json')
    payload = load_json(request / 'request.json', max_bytes=64_000_000)
    expected_id = digest({'campaign': ledger.campaign, 'job': attempt['job'],
                          'step': attempt['op_key'], 'request_sha256': digest(payload)})
    if binding != {'request_id': expected_id, 'request_sha256': digest(payload)}:
        raise Invalid('Recovered reply does not bind the original model request')
    wire = Path(spool) / expected_id
    transport_reply = response(spool, expected_id)
    if transport_reply is None:
        raise NeedsReview('The original control reply has not arrived')
    transport, raw_bytes = transport_reply
    wire_request = load_json(wire / 'request.json')
    if (wire_request.get('kind') != 'model'
            or wire_request.get('body_sha256') != hashlib.sha256(canonical(payload).encode()).hexdigest()
            or wire_request.get('policy_sha256') != ledger.config['provider']['relay_policy_sha256']
            or digest(load_json(Path(spool) / 'policy.json')) != wire_request['policy_sha256']):
        raise Invalid('Original relay policy or request payload changed')
    receipt = load_json(request / 'receipt.json')
    if (receipt.get('attempt_id') != attempt['id'] or receipt.get('synthetic') is not False
            or receipt.get('request_sha256') != digest(payload)
            or receipt.get('response_sha256') != hashlib.sha256(raw_bytes).hexdigest()
            or file_hash(request / 'response.json') != receipt['response_sha256']
            or receipt.get('http_status') != 200 or transport.get('http_status') != 200):
        raise Invalid('Only an unchanged complete successful provider receipt can release its hold')
    raw = load_json(request / 'response.json', max_bytes=32_000_000)
    actual = raw_usage(raw, ledger.config['pricing'], receipt['image_presentations'])
    reserve = json.loads(attempt['reserve'])
    if (raw.get('model') not in ledger.config['provider']['accepted_returned_models']
            or actual != transport.get('accounting')
            or any(value > reserve.get(key, 0) for key, value in actual.items())):
        raise Invalid('Recovered provider identity or usage differs from the original control accounting')
    if require_settled:
        if attempt['state'] != 'done' or attempt['actual'] is None:
            raise NeedsReview('The original provider usage has not been settled')
        result = json.loads(attempt['result'])
        recorded = json.loads(attempt['actual'])
        if (any(recorded.get(k, 0) != v for k, v in actual.items())
                or any(v for k, v in recorded.items() if k not in actual)
                or result.get('request_sha256') != digest(payload)
                or result.get('response_sha256') != receipt['response_sha256']
                or result.get('returned_model') != raw['model']):
            raise Invalid('Original accounted reply or usage changed after settlement')
    return {'campaign': ledger.campaign, 'attempt_id': attempt['id'], 'job': attempt['job'],
            'op_key': attempt['op_key'], 'request_id': expected_id,
            'provider_receipt_sha256': file_hash(request / 'receipt.json'),
            'control_receipt_sha256': file_hash(wire / 'response-receipt.json'),
            'response_sha256': receipt['response_sha256'], 'recorded_usage': actual}


def release_successful_receipt_hold(allocation_root, campaign_root, spool_root, key):
    from .campaign import controller_lock, open_campaign

    root, campaign = Path(allocation_root).resolve(), Path(campaign_root).resolve()
    with controller_lock(campaign), controller_lock(root):
        locked, ledger, _ = open_campaign(campaign, validate_runtime=False, load_samples=False)
        if ledger.blocked() or ledger.summary()['unresolved_requests']:
            raise NeedsReview('The original campaign still has unresolved accounting')
        state = load_json(root / 'registry.json')
        if key in state.get('hold_resolutions', {}):
            return verify_receipt_hold_release(root, key, state['hold_resolutions'][key])
        held = load_json(root / 'execution-holds' / (key + '.json'))
        _validate_hold(held, key, ledger.campaign)
        attempt = next((a for a in ledger.store.attempts(held['evidence']['job'])
                        if a['id'] == held['evidence']['attempt_id']), None)
        if attempt is None:
            raise Invalid('Original held attempt is missing')
        if state['campaigns'].get(ledger.campaign, {}).get('locked_sha256') != digest(locked):
            raise Invalid('Recovered receipt does not belong to the original allocation enrollment')
        evidence = _reply_evidence(ledger, attempt, Path(spool_root))
        receipt = {'schema': 'avb.authenticated-response-hold-release.v1', 'hold_sha256': key,
                   'campaign_root': str(campaign), 'spool_root': str(Path(spool_root).resolve()),
                   'locked_sha256': file_hash(campaign / 'locked.json'), 'evidence': evidence,
                   'new_model_requests': 0, 'deadline_extended': False}
        write_json(root / 'execution-hold-resolutions' / (key + '.json'), receipt, immutable=True)
        state.setdefault('hold_resolutions', {})[key] = digest(receipt)
        write_json(root / 'registry.json', state)
        return receipt


def _validate_hold(held, key, campaign):
    evidence = held.get('evidence', {})
    if (digest(held) != key or held.get('reason') !=
            'Original model request outcome unresolved; pause all allocation inference'
            or set(evidence) != {'campaign', 'attempt_id', 'job'} or evidence['campaign'] != campaign):
        raise Invalid('A recovered reply cannot release an unrelated execution hold')


def verify_receipt_hold_release(root, key, expected_sha256):
    from .campaign import open_campaign

    root = Path(root)
    receipt = load_json(root / 'execution-hold-resolutions' / (key + '.json'))
    if (digest(receipt) != expected_sha256 or receipt.get('hold_sha256') != key
            or receipt.get('schema') != 'avb.authenticated-response-hold-release.v1'
            or receipt.get('new_model_requests') != 0 or receipt.get('deadline_extended') is not False):
        raise Invalid('Recovered-reply hold release identity changed')
    campaign = Path(receipt['campaign_root'])
    if file_hash(campaign / 'locked.json') != receipt['locked_sha256']:
        raise Invalid('Original recovered campaign changed')
    locked, ledger, _ = open_campaign(campaign, validate_runtime=False, load_samples=False)
    held = load_json(root / 'execution-holds' / (key + '.json'))
    _validate_hold(held, key, ledger.campaign)
    if load_json(root / 'registry.json')['campaigns'].get(ledger.campaign, {}).get('locked_sha256') != digest(locked):
        raise Invalid('Original recovered enrollment changed')
    attempt = next((a for a in ledger.store.attempts(held['evidence']['job'])
                    if a['id'] == held['evidence']['attempt_id']), None)
    if attempt is None or _reply_evidence(ledger, attempt, Path(receipt['spool_root'])) != receipt['evidence']:
        raise Invalid('Original recovered reply evidence changed')
    return receipt
