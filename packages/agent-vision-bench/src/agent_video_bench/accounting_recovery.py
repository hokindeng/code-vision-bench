"""Apply a finite owner-approved error policy to original suite receipts.

This administrative helper never submits HTTP, executes generated programs,
loads models, changes experiment identities, or extends an episode's clock.
The original frozen runner remains responsible for any subsequent work.
"""
from __future__ import annotations

import json
from pathlib import Path

from .accounting import (abandonment_summary, clear_transient_legacy_hold_check, release_abandonment_hold,
                         resume_unexecuted_one_pass, settle_terminal_error)
from .allocation import execution_holds, hold
from .campaign import controller_lock, open_campaign
from .common import Invalid, NeedsReview, digest, file_hash, load_json, write_json
from .error_policy import (circuit_status, persist_terminal_error_policy,
                           resolution_policy, validate_terminal_error_policy)
from .receipt_recovery import recover_successful_receipts, release_successful_receipt_hold


def validate_recovery_budget(suite_root, suite, campaigns, allocation, approval, *, effective_cap=None):
    """Keep one total ceiling when unit caps are reserved sequentially."""
    total = effective_cap if effective_cap is not None else allocation['plan']['api_cap_usd'] * 1_000_000
    caps = [locked['config']['limits']['campaign_usd_micros'] for _, locked in campaigns]
    if total != approval['total_allocation_usd_micros']:
        raise Invalid('Original allocation budget changed')
    if sum(caps) == approval['api_cap_usd_micros']:
        return
    intent_path = Path(suite_root) / 'preparation-intent.json'
    if not intent_path.is_file():
        raise Invalid('Original suite budget changed')
    intent = load_json(intent_path)
    if (digest(intent) != suite.get('preparation_sha256')
            or intent.get('plan', {}).get('budget_enrollment') != 'sequential_units'
            or approval['api_cap_usd_micros'] != total
            or not caps or any(type(cap) is not int or not 0 < cap <= total for cap in caps)
            or any(locked['config'].get('authorization', {}).get('allocation_sha256') != digest(allocation)
                   for _, locked in campaigns)):
        raise Invalid('Sequential recovery must retain the frozen enrollment plan and total ceiling')


def recover_suite_errors(suite_root, spool_root, allocation_root, approval, *, resume_saved_siblings=True):
    suite_root, spool_root, allocation_root = map(Path, (suite_root, spool_root, allocation_root))
    suite = load_json(suite_root / 'suite.json')
    if (digest(suite) != approval['suite_sha256']
            or load_json(suite_root / 'identity.json')['suite_sha256'] != digest(suite)):
        raise Invalid('Approved suite identity changed')
    relay_policy = load_json(spool_root / 'policy.json')
    validate_terminal_error_policy(approval, relay_policy)
    campaigns = [(Path(row['path']), load_json(Path(row['path']) / 'locked.json')) for row in suite['campaigns']]
    bindings = [{'campaign': locked['campaign'], 'locked_sha256': file_hash(root / 'locked.json')}
                for root, locked in campaigns]
    if sorted(bindings, key=lambda r: r['campaign']) != sorted(approval['campaigns'], key=lambda r: r['campaign']):
        raise Invalid('Approval does not cover exactly this suite')
    allocation = load_json(allocation_root / 'allocation.json')
    from .allocation import effective_api_cap
    validate_recovery_budget(suite_root, suite, campaigns, allocation, approval,
                             effective_cap=effective_api_cap(allocation_root, allocation))
    destination = suite_root / 'accounting-recovery'
    persist_terminal_error_policy(destination / 'policy.json', approval, relay_policy)
    with controller_lock(destination):
        rows, decisions = [], {}
        for path in sorted(spool_root.glob('*/response-receipt.json')):
            receipt = load_json(path)
            request = load_json(path.parent / 'request.json')
            if request['kind'] != 'model':
                continue
            if (receipt['request_sha256'] != digest(request)
                    or receipt['response_sha256'] != file_hash(path.parent / 'response.json')):
                raise Invalid('Original relay receipt changed during administrative recovery')
            decision_path = path.parent / 'terminal-error-resolution.json'
            state = 'done' if receipt.get('accounting') is not None else 'uncertain'
            if decision_path.exists():
                decision = load_json(decision_path)
                resolution_policy(approval, decision, decision_path)
                if (decision.get('schema') != 'avb.control-terminal-error.v1'
                        or decision.get('suite_sha256') != digest(suite)
                        or decision.get('request_id') != request['request_id']
                        or decision.get('request_sha256') != digest(request)
                        or decision.get('control_receipt_sha256') != file_hash(path)
                        or decision.get('response_sha256') != receipt['response_sha256']
                        or decision.get('provider_actual_known') is not False
                        or decision.get('permanent_no_repost') is not True):
                    raise Invalid('Conservative control settlement changed')
                decisions[request['request_id']] = decision
                state = 'closed_error'
            rows.append({'kind': 'model', 'state': state, 'received_epoch': receipt['received_epoch'],
                         'request_sha256': digest(request)})
        if len(decisions) > approval['maximum_closed_server_errors']:
            raise Invalid('Server-error closure exceeded the approved count')
        circuit = circuit_status(rows, approval)
        if circuit['stop_reason']:
            hold(allocation_root, circuit['stop_reason'], {'suite_sha256': digest(suite),
                 'terminal_error_policy_sha256': digest(approval)})
        result = {'schema': 'avb.suite-error-recovery.v1', 'policy_sha256': digest(approval),
                  'suite_sha256': digest(suite), 'closed': [], 'resumed_siblings': [], 'pending': [],
                  'recovered_receipts': [], 'cleared_legacy_checks': [],
                  'circuit': circuit, 'new_model_requests': 0, 'new_expert_forwards': 0}
        for root, locked in campaigns:
            result['recovered_receipts'].extend(recover_successful_receipts(root, spool_root))
            cleared = clear_transient_legacy_hold_check(root, allocation_root, spool_root)
            if cleared is not None:
                result['cleared_legacy_checks'].append(cleared)
            _, ledger, _ = open_campaign(root, validate_runtime=False, load_samples=False)
            for job in ledger.store.jobs(ledger.campaign):
                for attempt in ledger.store.attempts(job['id']):
                    if attempt['kind'] != 'model' or attempt['state'] != 'uncertain':
                        continue
                    request = root / 'trials' / job['id'] / 'requests' / f"{int(attempt['op_key'].split(':')[1]):04d}"
                    binding = load_json(request / 'transport-request.json')
                    decision = decisions.get(binding['request_id'])
                    if decision is None or not (request / 'receipt.json').exists():
                        result['pending'].append({'campaign': ledger.campaign, 'attempt_id': attempt['id']})
                        continue
                    receipt = load_json(request / 'receipt.json')
                    reserve = json.loads(attempt['reserve'])['usd_micros']
                    if (decision['budget_charge_usd_micros'] != reserve
                            or receipt['response_sha256'] != decision['response_sha256']):
                        raise Invalid('GPU reservation or response differs from the original control settlement')
                    exact = {'schema': 'avb.terminal-error-approval.v1', 'approved_by': approval['approved_by'],
                        'authorization_reference': approval['authorization_reference'],
                        'batch_policy_sha256': digest(approval), 'campaign': ledger.campaign,
                        'locked_sha256': file_hash(root / 'locked.json'), 'attempt_id': attempt['id'],
                        'job': job['id'], 'op_key': attempt['op_key'], 'request_id': binding['request_id'],
                        'reserve_usd_micros': reserve, 'permanent_no_repost': True, 'charge_full_reservation': True,
                        'provider_actual_known': False, 'record_failed_trial': True,
                        'http_status': receipt['http_status'], 'response_sha256': file_hash(request / 'response.json'),
                        'receipt_sha256': file_hash(request / 'receipt.json')}
                    try:
                        closed = settle_terminal_error(root, exact)
                        result['closed'].append(closed)
                    except NeedsReview:
                        result['pending'].append({'campaign': ledger.campaign, 'attempt_id': attempt['id']})
            if ledger.blocked() or ledger.summary()['unresolved_requests']:
                continue
            for key, row in execution_holds(allocation_root).items():
                evidence = row['evidence']
                if evidence.get('campaign') != ledger.campaign or not evidence.get('job'):
                    continue
                attempts = ledger.store.attempts(evidence['job'])
                if any(a['id'] == evidence.get('attempt_id') and a['state'] == 'done' for a in attempts):
                    release_successful_receipt_hold(allocation_root, root, spool_root, key)
            for closed in abandonment_summary(ledger)['records']:
                decision = decisions.get(closed['request_id'])
                if decision is None:
                    continue
                for key, row in execution_holds(allocation_root).items():
                    evidence = row['evidence']
                    if evidence.get('campaign') == ledger.campaign and evidence.get('attempt_id') == closed['attempt_id']:
                        release_abandonment_hold(allocation_root, root, key, closed)
                if resume_saved_siblings and not circuit['stop_reason']:
                    for sibling in ledger.store.jobs(ledger.campaign):
                        if sibling['state'] != 'failed' or sibling['detail'] != 'needs_review: Campaign is blocked':
                            continue
                        try:
                            resumed = resume_unexecuted_one_pass(root, sibling['id'], closed)
                            result['resumed_siblings'].append({'campaign_root': str(root), **resumed})
                        except NeedsReview:
                            pass  # Expired/executed work remains a recorded failure.
        result['remaining_holds'] = sorted(execution_holds(allocation_root))
        write_json(destination / 'receipts' / (digest(result) + '.json'), result, immutable=True)
        write_json(destination / 'latest.json', result)
        return result
