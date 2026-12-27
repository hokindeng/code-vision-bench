"""Owner-authorized closure of a terminated, unreturned HTTP request.

Both the original node failure and the control-side transport are retained.
No HTTP is sent, no actual usage is invented, and an in-flight worker cannot
be closed through this entrypoint.
"""
from pathlib import Path

from .campaign import controller_lock
from .common import Invalid, NeedsReview, digest, file_hash, identifier, load_json, write_json


def terminated_transport_evidence(root, request_id):
    """Read proof that an original HTTP attempt ended without a usable reply."""
    root = Path(root)
    key = identifier(request_id, 'original request identity')
    directory = root/key
    request = load_json(directory/'request.json')
    row = load_json(root/'state.json')['requests'].get(key)
    if (row is None or row['kind'] != 'model' or row['request_sha256'] != digest(request)
            or request['request_id'] != key or request['body_sha256'] != file_hash(directory/'body.json')):
        raise Invalid('Original control request or reservation changed')
    if any((directory/name).exists() for name in ['response.json', 'response-receipt.json']):
        raise NeedsReview('An original reply exists; reconcile its real outcome')
    transport_root = directory/'http'
    intent = load_json(transport_root/'intent.json')
    transport = load_json(transport_root/'transport.json')
    if (intent['client_request_id'] != key or transport['client_request_id'] != key
            or intent['body_sha256'] != request['body_sha256']
            or transport['complete'] is not False or transport['ended_epoch'] < transport['started_epoch']
            or transport.get('curl_exit_code') == 0 or transport.get('provider_request_id') is not None):
        raise NeedsReview('Only a terminated unreturned transport without a provider receipt may close')
    for name, expected in transport['artifacts'].items():
        if name not in {'body', 'headers'}:
            raise Invalid('Unknown original transport artifact')
        path = transport_root/(name+'.bin')
        if path.is_symlink() or path.stat().st_size != expected['bytes'] or file_hash(path) != expected['sha256']:
            raise Invalid('Retained original transport bytes changed')
    return {'request_sha256': digest(request), 'transport_sha256': file_hash(transport_root/'transport.json'),
            'budget_charge_usd_micros': row['reserve'], 'provider_actual_known': False,
            'permanent_no_repost': True, 'record_failed_trial': True}


def _evidence(root, approval, resolution):
    if (approval.get('schema') != 'avb.lost-response-approval.v1'
            or approval.get('approved_by') != 'operator' or not approval.get('authorization_reference')
            or any(approval.get(k) is not True for k in
                   ['permanent_no_repost', 'charge_full_reservation', 'record_failed_trial'])
            or approval.get('provider_actual_known') is not False):
        raise Invalid('Original unreturned request requires explicit owner authorization')
    if (resolution.get('schema') != 'avb.abandoned-response.v1'
            or resolution.get('approval_sha256') != digest(approval)
            or resolution.get('response_recovered') is not False
            or resolution.get('provider_actual_known') is not False
            or resolution.get('permanent_no_repost') is not True
            or resolution.get('trial_state') != 'failed'
            or any(resolution.get(k) != approval.get(k) for k in ['campaign', 'attempt_id', 'job', 'request_id'])
            or resolution.get('budget_charge_usd_micros') != approval.get('reserve_usd_micros')):
        raise Invalid('Original node failure and retained reservation must match the approval')
    root = Path(root)
    key = identifier(approval['request_id'], 'original request identity')
    evidence = terminated_transport_evidence(root, key)
    if evidence['budget_charge_usd_micros'] != approval['reserve_usd_micros']:
        raise Invalid('Original control request or reservation changed')
    return evidence


def verify_control_abandonment(root, request_id):
    path = Path(root) / request_id / 'unreturned-resolution.json'
    record = load_json(path)
    if (record.get('schema') != 'avb.control-unreturned-resolution.v1'
            or record.get('request_id') != request_id
            or record.get('evidence') != _evidence(root, record['approval'], record['node_resolution'])):
        raise Invalid('Original unreturned control closure changed')
    row = load_json(Path(root) / 'state.json')['requests'][request_id]
    if row['state'] != 'closed_unreturned' or row.get('closure_sha256') != digest(record) or 'actual' in row:
        raise Invalid('Unknown usage must remain unknown and fully reserved')
    return record


def close_control_abandonment(root, approval, resolution):
    root = Path(root)
    with controller_lock(root):
        evidence = _evidence(root, approval, resolution)
        key = approval['request_id']
        state = load_json(root / 'state.json')
        row = state['requests'][key]
        if row['state'] == 'closed_unreturned':
            previous = verify_control_abandonment(root, key)
            if previous['approval'] != approval or previous['node_resolution'] != resolution:
                raise Invalid('A permanent closure cannot be reinterpreted')
            return previous
        if row['state'] != 'uncertain' or any(r['state'] == 'inflight' for r in state['requests'].values()):
            raise NeedsReview('Original HTTP requests must finish before administrative closure')
        record = {'schema': 'avb.control-unreturned-resolution.v1', 'request_id': key,
                  'approval': approval, 'node_resolution': resolution, 'evidence': evidence}
        write_json(root / 'accounting-checkpoints' / (digest(state) + '.json'), state, immutable=True)
        write_json(root / key / 'unreturned-resolution.json', record, immutable=True)
        row.update(state='closed_unreturned', closure_sha256=digest(record))
        known = {'done', 'closed_error', 'closed_unreturned'}
        if (state['blocked'] in {'HTTP outcome requires original receipt reconciliation',
                'previous HTTP intention has no durable response', 'model response has no reliable accounting'}
                and all(r['state'] in known for r in state['requests'].values() if r['kind'] == 'model')):
            state['blocked'] = None
        write_json(root / 'state.json', state)
        return verify_control_abandonment(root, key)
