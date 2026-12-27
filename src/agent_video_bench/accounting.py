"""Explicit owner-authorized conservative closure of unresolved model billing.

This is an administrative exception, never an automatic transport recovery.
The original reservation remains charged, actual usage remains NULL, the trial
fails, and the original request cannot be dispatched again. Old runtime,
configuration, response spools and earlier events are retained.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

from .common import Invalid, NeedsReview, canonical, digest, file_hash, load_json, write_json


def abandonment_summary(ledger):
    with ledger.store.connect() as connection:
        rows = connection.execute("""SELECT attempts.* FROM attempts JOIN jobs ON jobs.id=attempts.job
            WHERE jobs.batch=? AND attempts.state='abandoned_response'""", (ledger.campaign,)).fetchall()
    records = []
    for row in rows:
        record = json.loads(row['result'])
        approval = load_json(ledger.root / 'accounting-resolutions' / record['approval_sha256'] / 'approval.json')
        if (row['actual'] is not None or record['schema'] != 'avb.abandoned-response.v1'
                or digest(approval) != record['approval_sha256']
                or approval['attempt_id'] != row['id'] or approval['job'] != row['job']
                or approval['reserve_usd_micros'] != json.loads(row['reserve'])['usd_micros']
                or record['budget_charge_usd_micros'] != approval['reserve_usd_micros']
                or record['provider_actual_known'] is not False or record['permanent_no_repost'] is not True
                or ledger.row(row['job'])['state'] != 'failed'):
            raise Invalid('Conservative response abandonment evidence changed')
        if record.get('response_recovered'):
            request = ledger.root / 'trials' / row['job'] / 'requests' / f"{int(row['op_key'].split(':')[1]):04d}"
            evidence = _verified_terminal_error(request, approval, row['id'])
            if record.get('terminal_error') != evidence:
                raise Invalid('Closed terminal error evidence changed')
        records.append(record)
    return {'abandoned_requests': len(records),
            'conservative_usd_micros': sum(r['budget_charge_usd_micros'] for r in records),
            'provider_actual_known': not bool(records), 'records': records}


def abandon_response(campaign_root, approval):
    """Apply one explicit approval, transactionally and without any network call."""
    return _close_response(campaign_root, approval, received_error=False)


def settle_terminal_error(campaign_root, approval):
    """An approved complete HTTP error keeps its original receipt and full cap.

    This is never an automatic retry, a zero-cost assumption, or authorization
    to discard a valid model response. An error without usage needs its own
    explicit approval; an earlier lost-response approval cannot authorize it.
    """
    return _close_response(campaign_root, approval, received_error=True)


def resume_unexecuted_one_pass(campaign_root, job, resolution):
    """Resume a saved valid reply interrupted solely by a sibling accounting hold.

    No model or code execution occurs here. The original request, tool plan,
    start time and deadlines survive. Completed/invalid/timed-out predictions
    cannot be reclassified. The frozen runner subsequently replays the receipt.
    """
    from .campaign import controller_lock, open_campaign
    root = Path(campaign_root).resolve()
    with controller_lock(root):
        _, ledger, _ = open_campaign(root, validate_runtime=False, load_samples=False)
        if (resolution not in abandonment_summary(ledger)['records']
                or not resolution.get('response_recovered') or ledger.blocked()
                or ledger.summary()['unresolved_requests']
                or (root / 'prediction-seal.json').exists()):
            raise NeedsReview('An unresolved or sealed campaign cannot resume a blocked sibling')
        row = ledger.row(job)
        destination = root / 'accounting-resolutions' / resolution['approval_sha256'] / ('resume-' + job + '.json')
        if destination.exists():
            return load_json(destination)
        if (json.loads(row['definition'])['arm'] != 'one_pass' or row['state'] != 'failed'
                or row['detail'] != 'needs_review: Campaign is blocked'
                or row['started'] is None or time.time() >= ledger.config['deadline_epoch']
                or time.time() >= row['started'] + ledger.config['limits']['episode_wall_seconds']):
            raise NeedsReview('Only an unexpired one-pass sibling interrupted by the exact accounting hold may resume')
        attempts = ledger.store.attempts(job)
        if (len(attempts) != 1 or attempts[0]['state'] != 'done'
                or attempts[0]['kind'] != 'model' or attempts[0]['op_key'] != 'model:0'
                or attempts[0]['actual'] is None or ledger.code_execution(job)['invocation_intents']
                or (root / 'trials' / job / 'submission-seal.json').exists()):
            raise NeedsReview('Sibling must have exactly one accounted reply and no executed program')
        request = root / 'trials' / job / 'requests/0000'
        receipt = load_json(request / 'receipt.json')
        if (receipt.get('http_status') != 200 or receipt.get('synthetic') is not False
                or receipt.get('attempt_id') != attempts[0]['id']
                or receipt.get('response_sha256') != file_hash(request / 'response.json')
                or receipt.get('request_sha256') != digest(load_json(request / 'request.json', max_bytes=64_000_000))):
            raise Invalid('The original successful reply is missing or changed')
        with ledger.store.connect() as connection:
            operations = [dict(r) for r in connection.execute('SELECT * FROM avb_operations WHERE job=?', (job,))]
        if (len(operations) != 2 or {r['key'] for r in operations} != {'call:0', 'execute:1'}
                or any(r['state'] != 'prepared' or r['result'] is not None for r in operations)):
            raise NeedsReview('Only the original unexecuted complete tool plan may resume')
        record = {'schema': 'avb.unexecuted-reply-resume.v1', 'job': job,
                  'accounting_resolution_sha256': digest(resolution),
                  'original_started_epoch': row['started'], 'original_failure': row['detail'],
                  'original_attempt_id': attempts[0]['id'], 'receipt_sha256': file_hash(request / 'receipt.json'),
                  'response_sha256': file_hash(request / 'response.json'), 'new_model_requests': 0,
                  'deadline_extended': False}
        write_json(destination.with_name(destination.stem + '-intent.json'), record, immutable=True)
        with ledger.store.tx() as connection:
            current = connection.execute('SELECT state,detail,started FROM jobs WHERE id=?', (job,)).fetchone()
            if current['state'] != 'failed' or current['detail'] != row['detail'] or current['started'] != row['started']:
                raise NeedsReview('Sibling changed before zero-request recovery')
            connection.execute("UPDATE jobs SET state='queued',owner=NULL,lease_until=NULL WHERE id=?", (job,))
            ledger.store._event(connection, job, 'resume_unexecuted_reply_after_accounting_hold', record)
        write_json(destination, record, immutable=True)
        return record


def _verified_terminal_error(request, approval, attempt_id):
    response_path, receipt_path = request / 'response.json', request / 'receipt.json'
    response = load_json(response_path, max_bytes=32_000_000)
    receipt = load_json(receipt_path)
    binding = load_json(request / 'transport-request.json')
    status = receipt.get('http_status')
    if (approval.get('schema') != 'avb.terminal-error-approval.v1'
            or not isinstance(response, dict) or set(response) != {'error'} or not isinstance(response['error'], dict)
            or not response['error'] or status not in {500, 502, 503, 504}
            or receipt.get('schema') != 'avb.provider-receipt.v1'
            or receipt.get('synthetic') is not False or receipt.get('attempt_id') != attempt_id
            or receipt.get('request_sha256') != binding['request_sha256']
            or receipt.get('response_sha256') != file_hash(response_path)
            or approval.get('http_status') != status
            or approval.get('response_sha256') != file_hash(response_path)
            or approval.get('receipt_sha256') != file_hash(receipt_path)):
        raise NeedsReview('Only the explicitly approved original complete server error may be closed')
    return {'http_status': status, 'response_sha256': file_hash(response_path),
            'receipt_sha256': file_hash(receipt_path)}


def _close_response(campaign_root, approval, *, received_error):
    from .campaign import controller_lock, open_campaign
    root = Path(campaign_root).resolve()
    schema = 'avb.terminal-error-approval.v1' if received_error else 'avb.lost-response-approval.v1'
    if (approval.get('schema') != schema
            or approval.get('approved_by') != 'operator' or not approval.get('authorization_reference')
            or approval.get('permanent_no_repost') is not True
            or approval.get('charge_full_reservation') is not True
            or approval.get('provider_actual_known') is not False
            or approval.get('record_failed_trial') is not True):
        raise Invalid('Explicit approval of conservative abandonment is required')
    with controller_lock(root):
        locked, ledger, _ = open_campaign(root, validate_runtime=False, load_samples=False)
        if (approval.get('campaign') != locked['campaign']
                or approval.get('locked_sha256') != file_hash(root / 'locked.json')):
            raise Invalid('Abandonment approval belongs to another frozen campaign')
        attempt = ledger.attempt(approval['job'], approval['op_key'])
        if (not attempt or attempt['id'] != approval['attempt_id'] or attempt['kind'] != 'model'
                or attempt['actual'] is not None
                or json.loads(attempt['reserve'])['usd_micros'] != approval['reserve_usd_micros']):
            raise Invalid('Approval does not match the original model reservation')
        key = digest(approval)
        if attempt['state'] == 'abandoned_response':
            existing = json.loads(attempt['result'])
            if existing['approval_sha256'] != key:
                raise Invalid('An abandoned request cannot be reinterpreted')
            abandonment_summary(ledger)
            return existing
        if attempt['state'] != 'uncertain' or ledger.row(attempt['job'])['state'] != 'uncertain_provider_result':
            raise Invalid('Only an unresolved, already blocked request may be abandoned')
        reason = ledger.summary()['review_reason']
        if not reason or not reason.startswith('Accounting:'):
            raise NeedsReview('A non-accounting review cannot be cleared by abandonment')
        step = int(attempt['op_key'].split(':')[1])
        request = root / 'trials' / attempt['job'] / 'requests' / f'{step:04d}'
        binding = load_json(request / 'transport-request.json')
        if (binding['request_id'] != approval['request_id']
                or digest(load_json(request / 'request.json', max_bytes=64_000_000)) != binding['request_sha256']):
            raise Invalid('Original provider request identity does not match approval')
        terminal_error = _verified_terminal_error(request, approval, attempt['id']) if received_error else None
        if not received_error and any((request / name).exists() for name in ('response.json', 'receipt.json', 'http/transport.json')):
            raise NeedsReview('A durable response exists; reconcile it instead of abandoning it')
        destination = root / 'accounting-resolutions' / key
        write_json(destination / 'approval.json', approval, immutable=True)
        if not (destination / 'prior-state.sqlite3').exists():
            ledger.backup(destination / 'prior-state.sqlite3')
        result = {'schema': 'avb.abandoned-response.v1', 'approval_sha256': key,
                  'campaign': ledger.campaign, 'attempt_id': attempt['id'], 'job': attempt['job'],
                  'request_id': binding['request_id'], 'budget_charge_usd_micros': approval['reserve_usd_micros'],
                  'provider_actual_known': False, 'response_recovered': received_error,
                  'permanent_no_repost': True, 'trial_state': 'failed'}
        if terminal_error:
            result['terminal_error'] = terminal_error
        with ledger.store.tx() as connection:
            current = connection.execute('SELECT state,actual FROM attempts WHERE id=?', (attempt['id'],)).fetchone()
            if current['state'] != 'uncertain' or current['actual'] is not None:
                raise NeedsReview('Original attempt changed before administrative settlement')
            connection.execute("UPDATE attempts SET state='abandoned_response',result=? WHERE id=?",
                               (canonical(result), attempt['id']))
            connection.execute("UPDATE jobs SET state='failed',owner=NULL,lease_until=NULL,detail=?,result=NULL WHERE id=?",
                               (('Complete server error; ' if received_error else 'Response lost; ')
                                + 'owner authorized full-reservation budget charge; actual provider charge unknown', attempt['job']))
            ledger.store._event(connection, attempt['job'],
                                'terminal_error_closed_by_owner' if received_error else 'response_abandoned_by_owner', result)
            pending = connection.execute("""SELECT 1 FROM attempts JOIN jobs ON jobs.id=attempts.job
                WHERE jobs.batch=? AND attempts.state IN ('inflight','uncertain')""", (ledger.campaign,)).fetchone()
            if not pending:
                connection.execute('UPDATE batches SET blocked=0 WHERE id=?', (ledger.campaign,))
                connection.execute('DELETE FROM avb_review WHERE batch=?', (ledger.campaign,))
        write_json(destination / 'resolution.json', result, immutable=True)
        abandonment_summary(ledger)
        return result


def release_abandonment_hold(allocation_root, campaign_root, hold_sha256, resolution):
    """Retain the original hold and add an audited, identity-bound release."""
    from .campaign import controller_lock, open_campaign
    from .allocation import execution_holds
    root, campaign_root = Path(allocation_root).resolve(), Path(campaign_root).resolve()
    with controller_lock(campaign_root), controller_lock(root):
        locked, ledger, _ = open_campaign(campaign_root, validate_runtime=False, load_samples=False)
        summary = abandonment_summary(ledger)
        if resolution not in summary['records'] or ledger.summary()['unresolved_requests'] or ledger.blocked():
            raise NeedsReview('Original campaign still has unresolved accounting')
        state = load_json(root / 'registry.json')
        enrollment = state['campaigns'].get(locked['campaign'])
        if not enrollment or enrollment['locked_sha256'] != digest(locked):
            raise Invalid('Resolution is not bound to the original allocation enrollment')
        path = root / 'execution-holds' / (hold_sha256 + '.json')
        hold = load_json(path) if path.exists() else state.get('execution_holds', {}).get(hold_sha256)
        if not isinstance(hold, dict):
            raise Invalid('The original execution hold is missing')
        evidence = hold['evidence']
        if (digest(hold) != hold_sha256 or evidence.get('campaign') != ledger.campaign
                or (evidence.get('attempt_id') not in (None, resolution['attempt_id']))
                or (evidence.get('request_id') not in (None, resolution['request_id']))):
            raise Invalid('The selected hold does not concern the approved original request')
        write_json(path, hold, immutable=True)
        receipt = {'schema': 'avb.execution-hold-release.v1', 'hold_sha256': hold_sha256,
                   'reason': 'Owner approved permanent request abandonment and full reservation charge',
                   'campaign_root': str(campaign_root), 'locked_sha256': file_hash(campaign_root / 'locked.json'),
                   'resolution': resolution, 'provider_actual_known': False}
        write_json(root / 'execution-hold-resolutions' / (hold_sha256 + '.json'), receipt, immutable=True)
        state.setdefault('hold_resolutions', {})[hold_sha256] = digest(receipt)
        write_json(root / 'registry.json', state)
        return {'released_hold': hold_sha256, 'remaining_holds': sorted(execution_holds(root, state)),
                'conservative_usd_micros': summary['conservative_usd_micros']}


def verify_hold_release(root, key, expected_sha256):
    """Fail closed if the original ledger, approval, or charged reserve changes."""
    from .campaign import open_campaign
    receipt = load_json(Path(root) / 'execution-hold-resolutions' / (key + '.json'))
    if receipt.get('schema') == 'avb.authenticated-response-hold-release.v1':
        from .receipt_recovery import verify_receipt_hold_release
        return verify_receipt_hold_release(root, key, expected_sha256)
    if receipt.get('schema') == 'avb.error-count-hold-release.v1':
        from .count_amendment import verify_count_hold_release
        return verify_count_hold_release(root, key, expected_sha256)
    if (digest(receipt) != expected_sha256 or receipt.get('hold_sha256') != key
            or receipt.get('schema') != 'avb.execution-hold-release.v1'):
        raise Invalid('Allocation hold release identity changed')
    campaign = Path(receipt['campaign_root'])
    if file_hash(campaign / 'locked.json') != receipt['locked_sha256']:
        raise Invalid('Original released campaign changed')
    _, ledger, _ = open_campaign(campaign, validate_runtime=False, load_samples=False)
    if receipt['resolution'] not in abandonment_summary(ledger)['records']:
        raise Invalid('The abandoned reservation is no longer retained')
    # This receipt proves that one historical request was permanently closed.
    # A later legitimate inflight request must not invalidate that proof. New
    # uncertainty has its own allocation hold and remains enforced separately.
    return receipt


def clear_transient_legacy_hold_check(campaign_root, allocation_root, spool_root):
    """Clear an old verifier's false block after all original replies are proven.

    The old verifier confused a later inflight request with an unresolved old
    charge. No failed trial is requeued: errors, clocks and paid requests remain
    unchanged. This only lets the original suite seal failures and move on.
    """
    from .allocation import execution_holds
    from .campaign import controller_lock, open_campaign
    from .receipt_recovery import _reply_evidence

    reason = 'The original campaign has unresolved accounting'
    root = Path(campaign_root).resolve()
    with controller_lock(root):
        _, ledger, _ = open_campaign(root, validate_runtime=False, load_samples=False)
        summary = ledger.summary()
        if not ledger.blocked() or summary['review_reason'] != reason:
            return None
        if summary['unresolved_requests'] or execution_holds(allocation_root):
            raise NeedsReview('Original accounting is still unresolved; legacy block retained')
        closed = abandonment_summary(ledger)['records']
        if not closed:
            raise Invalid('Legacy hold-check recovery requires an authenticated historical closure')
        jobs = ledger.store.jobs(ledger.campaign)
        if any(row['state'] == 'running' for row in jobs):
            raise NeedsReview('Original campaign controller must finish before administrative recovery')
        evidence = []
        for job in jobs:
            for attempt in ledger.store.attempts(job['id']):
                if attempt['kind'] != 'model':
                    continue
                if attempt['state'] == 'done':
                    evidence.append(_reply_evidence(ledger, attempt, Path(spool_root)))
                elif attempt['state'] != 'abandoned_response':
                    raise NeedsReview('Every original paid request must be accounted before clearing the block')
        with ledger.store.connect() as connection:
            original = dict(connection.execute('SELECT * FROM avb_review WHERE batch=?',
                                               (ledger.campaign,)).fetchone())
        record = {'schema': 'avb.legacy-hold-check-recovery.v1', 'campaign': ledger.campaign,
                  'locked_sha256': file_hash(root/'locked.json'), 'original_review': original,
                  'closed_request_resolutions': [digest(row) for row in closed],
                  'successful_original_replies': evidence,
                  'jobs': [{'id': row['id'], 'state': row['state'], 'started': row['started'],
                            'detail': row['detail']} for row in jobs],
                  'requeued_trials': 0, 'new_model_requests': 0, 'deadline_extended': False}
        destination = root/'accounting-resolutions'/('legacy-hold-check-'+digest(record)+'.json')
        write_json(destination.with_name(destination.stem+'-intent.json'), record, immutable=True)
        with ledger.store.tx() as connection:
            current = connection.execute('SELECT * FROM avb_review WHERE batch=?', (ledger.campaign,)).fetchone()
            if current is None or dict(current) != original:
                raise NeedsReview('Original review changed during administrative recovery')
            if connection.execute("SELECT 1 FROM attempts JOIN jobs ON jobs.id=attempts.job "
                                  "WHERE jobs.batch=? AND attempts.state IN ('inflight','uncertain')",
                                  (ledger.campaign,)).fetchone():
                raise NeedsReview('An original request is still unsettled')
            connection.execute('UPDATE batches SET blocked=0 WHERE id=?', (ledger.campaign,))
            connection.execute('DELETE FROM avb_review WHERE batch=?', (ledger.campaign,))
            for job in jobs:
                ledger.store._event(connection, job['id'], 'legacy_hold_check_cleared_without_trial_retry',
                                    {'receipt_sha256': digest(record), 'original_review': original})
        write_json(destination, record, immutable=True)
        return record
