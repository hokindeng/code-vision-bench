"""Owner-approved handling of complete server errors; never HTTP retries.

The approval is an immutable administrative overlay on a frozen relay policy.
Missing/partial responses, rate limits, successful replies and unknown usage
formats remain subject to the ordinary accounting hold.
"""
from __future__ import annotations

from pathlib import Path

from .common import Invalid, digest, file_hash, identifier, load_json, write_json


def validate_terminal_error_policy(approval, relay_policy):
    if (approval.get('schema') != 'avb.terminal-error-policy.v1'
            or approval.get('approved_by') != 'operator'
            or not approval.get('authorization_reference')
            or approval.get('relay_policy_sha256') != digest(relay_policy)
            or approval.get('api_cap_usd_micros') != relay_policy['api_cap_usd_micros']
            or approval.get('deadline_epoch') != relay_policy['deadline_epoch']
            or approval.get('permanent_no_repost') is not True
            or approval.get('charge_full_reservation') is not True
            or approval.get('provider_actual_known') is not False
            or approval.get('record_failed_trial') is not True):
        raise Invalid('Explicit finite server-error approval must match the original relay policy')
    identifier(approval.get('suite_sha256'), 'approved suite')
    for key in ('maximum_closed_server_errors', 'pause_at_consecutive_server_errors',
                'total_allocation_usd_micros'):
        if type(approval.get(key)) is not int or approval[key] <= 0:
            raise Invalid('Server-error approval requires explicit positive bounds')
    if (approval['pause_at_consecutive_server_errors'] > approval['maximum_closed_server_errors']
            or approval['api_cap_usd_micros'] > approval['total_allocation_usd_micros']):
        raise Invalid('Server-error approval has inconsistent bounds')
    campaigns = approval.get('campaigns')
    if (not isinstance(campaigns, list) or not campaigns
            or any(set(row) != {'campaign', 'locked_sha256'} for row in campaigns)
            or len({row['campaign'] for row in campaigns}) != len(campaigns)):
        raise Invalid('Server-error approval must bind the complete finite campaign list')
    for row in campaigns:
        identifier(row['campaign'], 'approved campaign')
        identifier(row['locked_sha256'], 'approved locked identity')
    extension = approval.get('count_extension')
    if extension is not None:
        if set(extension) != {'previous_policy', 'checkpoint', 'count_hold_sha256', 'control_state_sha256'}:
            raise Invalid('A count extension must bind the original policy and reconciled checkpoint')
        previous = extension['previous_policy']
        if 'count_extension' in previous:
            raise Invalid('Chained count extensions require a separately reviewed implementation')
        validate_terminal_error_policy(previous, relay_policy)
        changed = {'authorization_reference', 'maximum_closed_server_errors', 'count_extension'}
        if ({k: v for k, v in approval.items() if k not in changed}
                != {k: v for k, v in previous.items() if k not in changed}
                or approval['authorization_reference'] == previous['authorization_reference']
                or approval['maximum_closed_server_errors'] <= previous['maximum_closed_server_errors']):
            raise Invalid('The approval may change only the cumulative error bound')
        checkpoint = extension['checkpoint']
        if (not isinstance(checkpoint, dict) or not checkpoint
                or sum('resolution_sha256' in row for row in checkpoint.values())
                != previous['maximum_closed_server_errors']):
            raise Invalid('The extension must retain every previously settled error')
        for key, row in checkpoint.items():
            identifier(key, 'checkpoint request')
            if set(row) not in ({'receipt_sha256', 'response_sha256'},
                                {'receipt_sha256', 'response_sha256', 'resolution_sha256'}):
                raise Invalid('Unexpected checkpoint evidence')
            for value in row.values():
                identifier(value, 'checkpoint digest')
        for key in ('count_hold_sha256', 'control_state_sha256'):
            identifier(extension[key], key)
    return approval


def persist_terminal_error_policy(path, approval, relay_policy):
    """Append an explicitly approved extension; never overwrite the old policy."""
    validate_terminal_error_policy(approval, relay_policy)
    path = Path(path)
    extension = approval.get('count_extension')
    if extension:
        if not path.exists() or load_json(path) != extension['previous_policy']:
            raise Invalid('The original error policy must remain present and unchanged')
        write_json(path.parent / (path.stem + '-extensions') / (digest(approval) + '.json'),
                   approval, immutable=True)
    else:
        write_json(path, approval, immutable=True)


def resolution_policy(approval, resolution, path):
    """Only exact checkpointed old resolutions may retain the previous digest."""
    if resolution.get('policy_sha256') == digest(approval):
        return approval
    extension = approval.get('count_extension')
    if extension:
        previous = extension['previous_policy']
        row = extension['checkpoint'].get(resolution.get('request_id'), {})
        if (resolution.get('policy_sha256') == digest(previous)
                and row.get('resolution_sha256') == file_hash(path)
                and row.get('receipt_sha256') == resolution.get('control_receipt_sha256')
                and row.get('response_sha256') == resolution.get('response_sha256')):
            return previous
    raise Invalid('Error settlement is not covered by this approval or its exact retained checkpoint')


def verify_request_checkpoint(root, checkpoint):
    root = Path(root)
    rows = []
    for key, expected in checkpoint.items():
        directory = root / key
        request = load_json(directory / 'request.json')
        receipt = load_json(directory / 'response-receipt.json')
        if (request.get('kind') != 'model' or request.get('request_id') != key
                or receipt['request_sha256'] != digest(request)
                or file_hash(directory / 'response-receipt.json') != expected['receipt_sha256']
                or file_hash(directory / 'response.json') != expected['response_sha256']
                or receipt['response_sha256'] != expected['response_sha256']):
            raise Invalid('Original reconciled request bytes changed')
        closed = 'resolution_sha256' in expected
        if closed:
            if file_hash(directory / 'terminal-error-resolution.json') != expected['resolution_sha256']:
                raise Invalid('Original conservative settlement changed')
        elif receipt.get('accounting') is None:
            raise Invalid('An unresolved reply cannot be admitted by a count extension')
        rows.append({'kind': 'model', 'state': 'closed_error' if closed else 'done',
                     'received_epoch': receipt['received_epoch'], 'request_sha256': digest(request)})
    return rows


def is_complete_server_error(status, response, accounting):
    return (status in {500, 502, 503, 504} and accounting is None
            and isinstance(response, dict) and set(response) == {'error'}
            and isinstance(response['error'], dict) and bool(response['error']))


def circuit_status(rows, approval):
    """Completion order defines consecutive errors; once tripped it stays so.

    A later success must not erase an earlier pair of consecutive errors.
    Inflight requests may finish and are always collected, even after tripping.
    """
    ordered = sorted((r for r in rows if r['kind'] == 'model'
                      and r['state'] in {'done', 'closed_error'}),
                     key=lambda r: (r['received_epoch'], r['request_sha256']))
    total = consecutive = longest = 0
    for row in ordered:
        if row['state'] == 'closed_error':
            total += 1
            consecutive += 1
            longest = max(longest, consecutive)
        else:
            consecutive = 0
    reason = None
    if longest >= approval['pause_at_consecutive_server_errors']:
        reason = 'approved consecutive server-error stop reached'
    elif total >= approval['maximum_closed_server_errors']:
        reason = 'approved server-error count reached'
    return {'closed_server_errors': total, 'consecutive_server_errors': consecutive,
            'longest_consecutive_server_errors': longest, 'stop_reason': reason}
