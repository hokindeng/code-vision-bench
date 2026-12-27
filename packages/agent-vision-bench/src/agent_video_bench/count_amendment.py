"""Explicit, once-only recovery of a reconciled cumulative-error stop.

This module has no network or execution entry point. Both original policies,
every response, conservative charge, failed trial and unrelated hold survive.
"""
from pathlib import Path
import time

from .common import Invalid, NeedsReview, digest, file_hash, load_json, write_json
from .error_policy import (circuit_status, resolution_policy, validate_terminal_error_policy,
                           verify_request_checkpoint)


def _checkpoint(approval, relay_policy, spool):
    validate_terminal_error_policy(approval, relay_policy)
    extension = approval.get('count_extension')
    if not extension:
        raise Invalid('An explicit cumulative-error amendment is required')
    rows = verify_request_checkpoint(spool, extension['checkpoint'])
    before = circuit_status(rows, extension['previous_policy'])
    after = circuit_status(rows, approval)
    if before['stop_reason'] != 'approved server-error count reached' or after['stop_reason']:
        raise NeedsReview('Only the cumulative threshold may be released; consecutive stops remain')
    return extension, before, after


def resume_control_count(control):
    from .campaign import controller_lock
    approval, root = control.terminal_error_approval, control.root
    with controller_lock(root):
        extension, before, after = _checkpoint(approval, control.policy, root)
        destination = root / 'count-extension-resumes' / digest(approval)
        state = control._state()
        if state.get('count_extension_sha256') == digest(approval):
            receipt = load_json(destination / 'receipt.json')
            if receipt['policy_sha256'] != digest(approval):
                raise Invalid('Control count extension receipt changed')
            return receipt
        if (time.time() >= approval['deadline_epoch']
                or digest(state) != extension['control_state_sha256']
                or state['blocked'] != 'approved server-error count reached'
                or {k for k, row in state['requests'].items() if row['kind'] == 'model'} != set(extension['checkpoint'])
                or any(row['state'] not in {'done', 'closed_error'} for row in state['requests'].values())):
            raise NeedsReview('Reconcile all original requests and stop the idle relay before resuming')
        if circuit_status(state['requests'].values(), approval) != after:
            raise Invalid('Control state does not match original response completion order')
        for key, expected in extension['checkpoint'].items():
            if 'resolution_sha256' in expected:
                path = root / key / 'terminal-error-resolution.json'
                resolution_policy(approval, load_json(path), path)
        write_json(destination / 'original-state.json', state, immutable=True)
        state.update(blocked=None, terminal_error_circuit=after, count_extension_sha256=digest(approval))
        receipt = {'schema': 'avb.control-count-extension.v1', 'policy_sha256': digest(approval),
            'previous_policy_sha256': digest(extension['previous_policy']),
            'checkpoint_sha256': digest(extension['checkpoint']),
            'original_state_sha256': extension['control_state_sha256'],
            'resumed_state_sha256': digest(state), 'before': before, 'after': after,
            'new_model_requests': 0, 'new_expert_forwards': 0}
        write_json(destination / 'receipt.json', receipt, immutable=True)
        write_json(root / 'state.json', state)
        return receipt


def release_suite_count_hold(suite_root, spool_root, allocation_root, approval, control_receipt):
    from .accounting import abandonment_summary
    from .campaign import controller_lock, open_campaign
    suite_root, spool_root, allocation_root = map(Path, (suite_root, spool_root, allocation_root))
    relay_policy = load_json(spool_root / 'policy.json')
    extension, before, after = _checkpoint(approval, relay_policy, spool_root)
    suite = load_json(suite_root / 'suite.json')
    if digest(suite) != approval['suite_sha256']:
        raise Invalid('The approved suite changed')
    expected_control = {'schema': 'avb.control-count-extension.v1', 'policy_sha256': digest(approval),
        'previous_policy_sha256': digest(extension['previous_policy']),
        'checkpoint_sha256': digest(extension['checkpoint']),
        'original_state_sha256': extension['control_state_sha256'], 'before': before, 'after': after,
        'new_model_requests': 0, 'new_expert_forwards': 0}
    if any(control_receipt.get(k) != v for k, v in expected_control.items()):
        raise Invalid('The original control checkpoint was not reconciled under this approval')
    records, bindings = [], []
    for row in suite['campaigns']:
        root = Path(row['path'])
        locked, ledger, _ = open_campaign(root, validate_runtime=False, load_samples=False)
        bindings.append({'campaign': locked['campaign'], 'locked_sha256': file_hash(root / 'locked.json')})
        if ledger.blocked() or ledger.summary()['unresolved_requests']:
            raise NeedsReview('A pending campaign accounting issue cannot be cleared by the count extension')
        for resolution in abandonment_summary(ledger)['records']:
            expected = extension['checkpoint'].get(resolution['request_id'], {})
            if 'resolution_sha256' not in expected:
                continue
            decision = load_json(spool_root / resolution['request_id'] / 'terminal-error-resolution.json')
            if resolution['budget_charge_usd_micros'] != decision['budget_charge_usd_micros']:
                raise Invalid('Original GPU and control conservative charges differ')
            records.append({'campaign_root': str(root), 'locked_sha256': file_hash(root / 'locked.json'),
                            'resolution': resolution})
    if (sorted(bindings, key=lambda r: r['campaign']) != sorted(approval['campaigns'], key=lambda r: r['campaign'])
            or {r['resolution']['request_id'] for r in records}
            != {k for k, v in extension['checkpoint'].items() if 'resolution_sha256' in v}):
        raise Invalid('Every original failed trial and conservative charge must be retained')
    key = extension['count_hold_sha256']
    receipt = {'schema': 'avb.error-count-hold-release.v1', 'hold_sha256': key,
        'approval': approval, 'relay_policy': relay_policy, 'spool_root': str(spool_root),
        'suite_root': str(suite_root), 'control_receipt': control_receipt, 'settlements': records,
        'new_model_requests': 0, 'new_expert_forwards': 0}
    with controller_lock(allocation_root):
        state = load_json(allocation_root / 'registry.json')
        path = allocation_root / 'execution-hold-resolutions' / (key + '.json')
        if key in state.get('hold_resolutions', {}):
            verify_count_hold_release(allocation_root, key, state['hold_resolutions'][key])
            if load_json(path) != receipt:
                raise Invalid('An existing count amendment cannot be replaced')
            return receipt
        if time.time() >= approval['deadline_epoch']:
            raise NeedsReview('The original execution deadline has elapsed')
        _verify_original_hold(allocation_root, key, approval)
        write_json(path, receipt, immutable=True)
        state.setdefault('hold_resolutions', {})[key] = digest(receipt)
        write_json(allocation_root / 'registry.json', state)
    verify_count_hold_release(allocation_root, key, digest(receipt))
    return receipt


def _verify_original_hold(root, key, approval):
    extension = approval['count_extension']
    original = load_json(Path(root) / 'execution-holds' / (key + '.json'))
    expected = {'reason': 'approved server-error count reached', 'evidence': {
        'suite_sha256': approval['suite_sha256'],
        'terminal_error_policy_sha256': digest(extension['previous_policy'])}}
    if key != extension['count_hold_sha256'] or digest(original) != key or original != expected:
        raise Invalid('The amendment cannot release any other execution hold')


def verify_count_hold_release(root, key, expected_sha256):
    from .accounting import abandonment_summary
    from .campaign import open_campaign
    receipt = load_json(Path(root) / 'execution-hold-resolutions' / (key + '.json'))
    if (digest(receipt) != expected_sha256 or receipt.get('hold_sha256') != key
            or receipt.get('schema') != 'avb.error-count-hold-release.v1'):
        raise Invalid('Count amendment release evidence changed')
    approval = receipt['approval']
    _checkpoint(approval, receipt['relay_policy'], receipt['spool_root'])
    _verify_original_hold(root, key, approval)
    if digest(load_json(Path(receipt['suite_root']) / 'suite.json')) != approval['suite_sha256']:
        raise Invalid('Original suite identity changed after the count extension')
    for row in receipt['settlements']:
        campaign = Path(row['campaign_root'])
        if file_hash(campaign / 'locked.json') != row['locked_sha256']:
            raise Invalid('Original failed campaign identity changed')
        _, ledger, _ = open_campaign(campaign, validate_runtime=False, load_samples=False)
        if row['resolution'] not in abandonment_summary(ledger)['records']:
            raise Invalid('Original conservative charge or failed trial was removed')
    return receipt
