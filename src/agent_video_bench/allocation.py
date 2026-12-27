"""One finite allocation above independently recoverable campaign ledgers.

Campaign caps are reserved in full. Only a verified terminal prediction seal can
settle a cap to recorded actual usage. Expert jobs also share one finite registry.
Registration rejects duplicate trial identities and global development/source
overlap. No API or cloud operations occur in this module.
"""
from __future__ import annotations

import os
from pathlib import Path
import re

from .common import Invalid, LimitReached, NeedsReview, digest, file_hash, integer, load_json, write_json


def committed_cap(state, row):
    settled = state.get('settlements', {}).get(row['campaign'])
    return (settled.get('budget_charge_usd_micros', settled.get('actual_usd_micros'))
            if settled else row['api_cap_usd_micros'])


def effective_api_cap(root, document=None, state=None):
    """Read explicit operating funding without replacing the original plan."""
    root = Path(root)
    document = document if document is not None else load_json(root / 'allocation.json')
    state = state if state is not None else load_json(root / 'registry.json')
    original = document['plan']['api_cap_usd'] * 1_000_000
    binding = state.get('funding_amendment_sha256')
    if binding is None:
        return original
    amendment = load_json(root / 'funding-amendment.json')
    validate_funding_amendment(document, amendment)
    if digest(amendment) != binding:
        raise Invalid('Operating funding amendment changed')
    return amendment['api_cap_usd_micros']


def validate_funding_amendment(document, amendment):
    fields = {'schema', 'allocation_sha256', 'approved_by', 'authorization_reference',
              'original_api_cap_usd_micros', 'api_cap_usd_micros',
              'maximum_agent_sessions', 'episode_scientific_cap_usd_micros', 'rationale'}
    if (set(amendment) != fields or amendment['schema'] != 'avb.operating-funding.v1'
            or amendment['allocation_sha256'] != digest(document)
            or amendment['approved_by'] != 'operator' or not amendment['authorization_reference']
            or not amendment['rationale']):
        raise Invalid('An exact allocation and explicit operating authorization are required')
    original = document['plan']['api_cap_usd'] * 1_000_000
    for field in ('original_api_cap_usd_micros', 'api_cap_usd_micros',
                  'maximum_agent_sessions', 'episode_scientific_cap_usd_micros'):
        integer(amendment[field], field, 1)
    if (amendment['original_api_cap_usd_micros'] != original
            or amendment['maximum_agent_sessions'] != document['plan']['maximum_agent_sessions']
            or not original <= amendment['api_cap_usd_micros'] <=
                amendment['maximum_agent_sessions'] * amendment['episode_scientific_cap_usd_micros']):
        raise Invalid('Operating funding must retain the original finite research scope')
    return amendment


def amend_funding(root, amendment):
    """Append one operating envelope; retain all bills, identities and holds."""
    from .campaign import controller_lock
    root = Path(root)
    with controller_lock(root):
        document = load_json(root / 'allocation.json')
        validate_funding_amendment(document, amendment)
        state = load_json(root / 'registry.json')
        binding = digest(amendment)
        if state.get('funding_amendment_sha256') not in (None, binding):
            raise Invalid('A different funding amendment is already registered')
        write_json(root / 'funding-amendment.json', amendment, immutable=True)
        state['funding_amendment_sha256'] = binding
        write_json(root / 'registry.json', state)
    return {'allocation_sha256': digest(document), 'funding_amendment_sha256': binding,
            'original_api_cap_usd_micros': amendment['original_api_cap_usd_micros'],
            'effective_api_cap_usd_micros': amendment['api_cap_usd_micros'],
            'new_sessions': 0, 'new_model_requests': 0, 'holds_released': 0}


def hold(root, reason, evidence):
    """Persist an allocation-wide execution hold without altering child bills.

    Evidence contains only receipt identities, never credentials or prompts.
    Removing a hold is deliberately not an automatic recovery operation.
    """
    from .campaign import controller_lock
    if not isinstance(reason, str) or not reason.strip() or not isinstance(evidence, dict) or not evidence:
        raise Invalid('Execution hold requires an explicit reason and evidence')
    row = {'reason': reason, 'evidence': evidence}
    key = digest(row)
    # This independent immutable marker is authoritative even if another
    # controller currently owns the registry lock. A cross-campaign pause
    # must not be lost because two failures were reported concurrently.
    write_json(Path(root) / 'execution-holds' / (key + '.json'), row, immutable=True)
    with controller_lock(root):
        path = Path(root) / 'registry.json'
        state = load_json(path)
        state.setdefault('execution_holds', {})[key] = row
        write_json(path, state)
    return {'hold_sha256': key, **row}


def execution_holds(root, state=None):
    state = state if state is not None else load_json(Path(root) / 'registry.json')
    rows = dict(state.get('execution_holds', {}))
    for path in (Path(root) / 'execution-holds').glob('*.json'):
        row = load_json(path)
        if path.is_symlink() or digest(row) != path.stem:
            raise Invalid('Allocation hold identity changed')
        rows[path.stem] = row
    for key, identity in state.get('hold_resolutions', {}).items():
        if key not in rows:
            raise Invalid('The original released execution hold is missing')
        from .accounting import verify_hold_release
        verify_hold_release(root, key, identity)
        del rows[key]
    return rows


def check_execution_holds(root):
    if execution_holds(root):
        raise NeedsReview('Allocation execution is held pending original receipt reconciliation')


def hold_unresolved_attempt(ledger, attempt):
    """Propagate a newly uncertain paid attempt to all sibling campaigns."""
    authorization = ledger.config.get('authorization', {})
    variable = authorization.get('allocation_root_env')
    if variable is None:
        return
    if not os.environ.get(variable):
        raise Invalid('Allocation registry unavailable while recording an uncertain request')
    root = Path(os.environ[variable])
    document = load_json(root / 'allocation.json')
    if digest(document) != authorization.get('allocation_sha256'):
        raise Invalid('Uncertain request allocation identity changed')
    if ledger.campaign not in load_json(root / 'registry.json')['campaigns']:
        raise Invalid('Uncertain request campaign was not enrolled')
    return hold(root, 'Original model request outcome unresolved; pause all allocation inference',
                {'campaign': ledger.campaign, 'attempt_id': attempt['id'], 'job': attempt['job']})


def formal_readiness(document, readiness):
    """Validate the explicit, frozen release of an initially disabled phase.

    This is part of the campaign's existing formal-acceptance receipt, whose
    hash is frozen in its config. A smaller child campaign cannot substitute
    its own task-only acceptance for the allocation's complete readiness.
    No plan, budget, hold, or previously frozen campaign is changed here.
    """
    plan = document['plan']
    if type(plan.get('formal_execution_enabled')) is not bool:
        raise Invalid('Allocation must declare its initial formal execution gate')
    if (not isinstance(readiness, dict) or readiness.get('schema') != 'avb.allocation-readiness.v1'
            or readiness.get('formal_execution_enabled') is not True):
        raise Invalid('Formal allocation is disabled until its complete readiness receipt exists')
    if readiness.get('allocation_sha256') != digest(document):
        raise Invalid('Formal readiness belongs to a different allocation')
    if readiness.get('task_ids') != sorted(plan['formal_input_targets']):
        raise Invalid('Formal readiness must cover every allocated protocol')
    gates = plan.get('formal_gates')
    evidence = readiness.get('evidence')
    if (not isinstance(gates, list) or not gates or len(gates) != len(set(gates))
            or not isinstance(evidence, dict) or set(evidence) != set(gates)):
        raise Invalid('Formal readiness requires every allocation gate')
    for row in evidence.values():
        if (not isinstance(row, dict) or row.get('passed') is not True
                or not isinstance(row.get('receipt_sha256'), str)
                or re.fullmatch(r'[0-9a-f]{64}', row['receipt_sha256']) is None):
            raise Invalid('An allocation readiness gate is unresolved')
    return readiness


def initialize(root, plan, authorization):
    from .campaign import controller_lock
    if plan.get("schema") != "avb.allocation-plan.v1":
        raise Invalid("Explicit reviewed allocation required")
    for field in ("api_cap_usd", "maximum_agent_sessions"):
        integer(plan.get(field), field, 1)
    development_only = plan.get('development_only', False)
    if type(development_only) is not bool:
        raise Invalid('Explicit development-only allocation flag required')
    for field in ('formal_inputs', 'formal_agent_sessions'):
        integer(plan.get(field), field, 0 if development_only else 1)
    if development_only and (plan['formal_inputs'] or plan['formal_agent_sessions'] or plan.get('formal_input_targets')):
        raise Invalid('A development-only allocation cannot contain formal work')
    systems = plan.get('agent_systems')
    if systems is not None and (not development_only or not isinstance(systems, dict)
            or set(systems) != {'inspect-ai', 'codex-cli'}
            or any(not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v) for v in systems.values())
            or len(set(systems.values())) != len(systems)):
        raise Invalid('The system pilot requires two explicit distinct harness identities')
    # A fleet shard may own only formal work. Its development history remains
    # in the original coordinator allocation, never copied into new ledgers.
    integer(plan.get('shared_development_agent_sessions'), 'shared_development_agent_sessions', 0)
    if authorization.get("approved_by") != "operator" or not authorization.get("reference"):
        raise Invalid("Current allocation authorization is required")
    if (sum(plan["formal_input_targets"].values()) != plan["formal_inputs"]
            or plan["formal_input_targets"].get("V05", 0) % 2
            or plan["formal_agent_sessions"] + plan["shared_development_agent_sessions"] != plan["maximum_agent_sessions"]):
        raise Invalid("Allocation must preserve complete Sintel source pairs")
    with controller_lock(root):
        write_json(Path(root) / "allocation.json", {"plan": plan, "authorization": authorization}, immutable=True)
        path = Path(root) / "registry.json"
        if not path.exists():
            write_json(path, {"campaigns": {}})
    return digest(load_json(Path(root) / "allocation.json"))


def _campaign_entry(document, locked, campaign_root):
    from .campaign import formal_acceptance
    config = locked["config"]
    reference = config["authorization"]
    plan = document['plan']
    if config["mode"] not in {"development", "formal"}:
        raise Invalid("Real allocation requires real development or formal campaigns")
    if plan.get('development_only') and config['mode'] != 'development':
        raise Invalid('This allocation is restricted to the Agent development pilot')
    integer(config["limits"]["campaign_usd_micros"], "child campaign API cap", 1)
    if reference.get("allocation_sha256") != digest(document):
        raise Invalid("Campaign does not reference this authorized allocation")
    if config["provider"]["model"] != plan["candidate_primary_model"]:
        raise Invalid("Campaign changed the allocation's primary model")
    row = {"campaign": locked["campaign"], "locked_sha256": digest(locked),
           "api_cap_usd_micros": config["limits"]["campaign_usd_micros"],
           "mode": config["mode"], "trials": locked["trials"],
           "samples": [{"id": x["id"], "sha256": x["sha256"]} for x in locked["samples"]]}
    if plan.get('agent_systems') is not None:
        system = config.get('agent_system', 'inspect-ai')
        identity = digest(config['harness'])
        if plan['agent_systems'].get(system) != identity:
            raise Invalid('Campaign differs from the two frozen Agent systems')
        row['agent_system_sha256'] = identity
    if config['mode'] == 'formal':
        acceptance = formal_acceptance(locked, Path(campaign_root) / 'formal-acceptance.json')
        row['allocation_readiness'] = formal_readiness(document, acceptance.get('allocation_readiness'))
    return row


def _validate_scope(plan, combined):
    """Validate the whole planned denominator, independently of cap timing."""
    all_trials = [t for x in combined for t in x["trials"]]
    if len(all_trials) > plan["maximum_agent_sessions"]:
        raise LimitReached("Combined campaign sessions exceed the finite allocation")
    for mode, limit in (("development", plan["shared_development_agent_sessions"]), ("formal", plan["formal_agent_sessions"])):
        if sum(len(x["trials"]) for x in combined if x["mode"] == mode) > limit:
            raise LimitReached("Campaigns exceed the allocated phase's session count")
    keys, families = set(), {}
    for entry in combined:
        system = entry.get('agent_system_sha256')
        if plan.get('agent_systems') is not None and system not in plan['agent_systems'].values():
            raise Invalid('Unknown Agent system in the development allocation')
        if plan.get('agent_systems') is None and system is not None:
            raise Invalid('An ordinary allocation cannot acquire an undeclared second Agent system')
        for trial in entry['trials']:
            key = (trial["sample_sha256"], trial["arm"], trial["repeat"], system)
            if key in keys:
                raise Invalid("Duplicate trial across campaign ledgers")
            keys.add(key)
            families.setdefault(trial["source_family"], set()).add(trial["split"] == "sealed-confirmation")
    if any(len(v) > 1 for v in families.values()):
        raise Invalid("Source family straddles development and confirmation across campaigns")
    formal_by_task = {}
    for entry in combined:
        if entry["mode"] == "formal":
            for trial in entry["trials"]:
                formal_by_task.setdefault(trial["task_id"], set()).add(trial["sample_sha256"])
    if any(len(members) > plan["formal_input_targets"].get(task, 0) for task, members in formal_by_task.items()):
        raise LimitReached("Formal input count exceeds this node's task allocation")


def preview_enrollment(root, campaign_roots):
    """Check all future units before any execution, without reserving their caps."""
    from .campaign import open_campaign
    from .operating_scope import effective_scope_plan, validate_new_input_lengths
    document = load_json(Path(root) / 'allocation.json')
    state = load_json(Path(root) / 'registry.json')
    plan = effective_scope_plan(root, document, state)
    combined = dict(state['campaigns'])
    planned = []
    for path in campaign_roots:
        locked, _, _ = open_campaign(path, load_samples=False)
        row = _campaign_entry(document, locked, path)
        if row['campaign'] not in state['campaigns']:
            validate_new_input_lengths(locked, plan)
        if row['campaign'] in planned:
            raise Invalid('A sequential allocation cannot repeat a campaign')
        if row['campaign'] in combined and combined[row['campaign']] != row:
            raise Invalid('Registered campaign identity changed')
        if row['api_cap_usd_micros'] > effective_api_cap(root, document, state):
            raise LimitReached('A single unit cap exceeds the total allocation')
        combined[row['campaign']] = row
        planned.append(row['campaign'])
    if not planned:
        raise Invalid('Explicit sequential campaigns are required')
    _validate_scope(plan, list(combined.values()))
    return {'allocation_sha256': digest(document), 'campaigns': planned,
            'planned_trials': sum(len(combined[key]['trials']) for key in planned),
            'maximum_unit_cap_usd_micros': max(combined[key]['api_cap_usd_micros'] for key in planned),
            'cap_reservations_added': 0}


def enrollment_evidence(root, campaign_root):
    """Read the exact original registration, including after its settlement."""
    from .campaign import open_campaign
    document = load_json(Path(root) / 'allocation.json')
    locked, _, _ = open_campaign(campaign_root, load_samples=False)
    expected = _campaign_entry(document, locked, campaign_root)
    actual = load_json(Path(root) / 'registry.json')['campaigns'].get(locked['campaign'])
    if actual is None:
        raise NeedsReview('Campaign has no allocation reservation')
    if actual != expected:
        raise Invalid('Registered campaign identity changed')
    return {'allocation_sha256': digest(document), 'campaign': locked['campaign'],
            'enrollment_sha256': digest(actual)}


def enroll(root, campaign_root):
    from .campaign import controller_lock, open_campaign
    from .operating_scope import effective_scope_plan, validate_new_input_lengths
    locked, _, _ = open_campaign(campaign_root, validate_runtime=True)
    with controller_lock(root):
        document = load_json(Path(root) / "allocation.json")
        state = load_json(Path(root) / "registry.json")
        plan = effective_scope_plan(root, document, state)
        row = _campaign_entry(document, locked, campaign_root)
        old = state["campaigns"].get(locked["campaign"])
        if old is not None:
            if old != row:
                raise Invalid("Registered campaign identity changed")
            return row
        validate_new_input_lengths(locked, plan)
        combined = [*state["campaigns"].values(), row]
        if sum(committed_cap(state, x) for x in combined) > effective_api_cap(root, document, state):
            raise LimitReached("Combined campaign caps exceed this allocation's single API budget")
        _validate_scope(plan, combined)
        state["campaigns"][locked["campaign"]] = row
        write_json(Path(root) / "registry.json", state)
        return row


def require_enrolled(locked):
    authorization = locked["config"].get("authorization", {})
    variable = authorization.get("allocation_root_env")
    if variable is None:
        return
    value = os.environ.get(variable)
    if not value:
        raise Invalid("Allocation registry is unavailable; no model dispatch allowed")
    root = Path(value)
    check_execution_holds(root)
    document = load_json(root / "allocation.json")
    if digest(document) != authorization.get("allocation_sha256"):
        raise Invalid("Authorized allocation identity changed")
    state = load_json(root / "registry.json")
    if sum(committed_cap(state, row) for row in state['campaigns'].values()) > effective_api_cap(root, document, state):
        raise Invalid('Registered campaign funding exceeds its verified operating envelope')
    if locked['campaign'] in state.get('settlements', {}):
        raise Invalid('Settled campaign is permanently closed to new execution')
    entry = state["campaigns"].get(locked["campaign"])
    if entry is None or entry["locked_sha256"] != digest(locked):
        raise Invalid("Campaign is not enrolled in the single allocation budget")
    if locked['config']['mode'] == 'formal':
        formal_readiness(document, entry.get('allocation_readiness'))


def summary(root):
    from .operating_scope import effective_scope_plan
    document = load_json(Path(root) / "allocation.json")
    plan = document['plan']
    state = load_json(Path(root) / "registry.json")
    scope = effective_scope_plan(root, document, state)
    cap = effective_api_cap(root, document, state)
    entries = list(state["campaigns"].values())
    reserved = sum(committed_cap(state, x) for x in entries)
    expert_path = Path(root) / 'expert-registry.json'
    expert_jobs = sum(len(x['requests']) for x in load_json(expert_path)['bundles'].values()) if expert_path.exists() else 0
    return {"allocation": plan["name"], "api_cap_usd_micros": cap,
            "original_api_cap_usd_micros": plan["api_cap_usd"] * 1_000_000,
            "funding_amendment_sha256": state.get('funding_amendment_sha256'),
            "scope_amendment_sha256": state.get('scope_amendment_sha256'),
            "scope_followup_sha256": (state.get('scope_followups') or [{}])[-1].get('sha256'),
            "effective_formal_inputs": scope['formal_inputs'],
            "effective_formal_agent_sessions": scope['formal_agent_sessions'],
            "effective_development_agent_sessions": scope['shared_development_agent_sessions'],
            "reserved_campaign_caps_usd_micros": reserved,
            "unallocated_usd_micros": cap - reserved,
            "enrolled_campaigns": len(entries), "enrolled_trials": sum(len(x["trials"]) for x in entries),
            "settled_campaigns": len(state.get('settlements', {})),
            "enrolled_expert_jobs": expert_jobs,
            "execution_holds": execution_holds(root, state),
            "maximum_expert_jobs": plan['maximum_expert_jobs'],
            "accounting_scope": "Open child caps plus sealed usage and explicitly authorized conservative charges; original ledgers retained"}


def _terminal_settlement(campaign_root):
    from .campaign import open_campaign
    from .evaluation import verified_seal
    campaign_root = Path(campaign_root).resolve()
    locked, seal = verified_seal(campaign_root)
    _, ledger, _ = open_campaign(campaign_root, validate_runtime=False, load_samples=False)
    current = ledger.summary()
    if current != seal['summary'] or current['unresolved_requests'] or current['needs_review']:
        raise NeedsReview('Cannot settle changed or unresolved campaign accounting')
    terminal = {'completed', 'failed', 'budget_exhausted', 'deadline_exceeded'}
    if any(m['state'] not in terminal for m in seal['members']):
        raise NeedsReview('Cannot settle an uncertain or unfinished trial')
    actual = integer(current['usage']['usd_micros'], 'settled actual cost')
    cap = locked['config']['limits']['campaign_usd_micros']
    if actual > cap:
        raise NeedsReview('Recorded usage exceeded the authorized child cap')
    receipt = {'campaign': locked['campaign'], 'prediction_seal_sha256': file_hash(campaign_root / 'prediction-seal.json'),
               'locked_sha256': digest(locked), 'actual_usd_micros': actual,
               'released_usd_micros': cap - actual, 'original_cap_usd_micros': cap}
    from .accounting import abandonment_summary
    abandoned = abandonment_summary(ledger)
    if abandoned['abandoned_requests']:
        del receipt['actual_usd_micros']
        receipt.update(budget_charge_usd_micros=actual,
                       known_estimated_usd_micros=actual - abandoned['conservative_usd_micros'],
                       abandoned_response_accounting=abandoned)
    return locked, receipt


def settlement_evidence(root, campaign_root):
    """Verify a durable settlement without changing the ledger or registry."""
    locked, expected = _terminal_settlement(campaign_root)
    state = load_json(Path(root) / 'registry.json')
    actual = state.get('settlements', {}).get(locked['campaign'])
    if actual is None:
        raise NeedsReview('Campaign has no terminal allocation settlement')
    if actual != expected:
        raise Invalid('Terminal settlement changed')
    return {'enrollment': enrollment_evidence(root, campaign_root), 'settlement': actual}


def settle(root, campaign_root):
    """Close a fully reconciled sealed campaign and release only unused cap."""
    from .campaign import controller_lock
    with controller_lock(campaign_root):
        locked, receipt = _terminal_settlement(campaign_root)
        with controller_lock(root):
            state = load_json(Path(root) / 'registry.json')
            row = state['campaigns'].get(locked['campaign'])
            if row is None or row['locked_sha256'] != digest(locked):
                raise Invalid('Only this allocation\'s original campaign can be settled')
            settlements = state.setdefault('settlements', {})
            if locked['campaign'] in settlements and settlements[locked['campaign']] != receipt:
                raise Invalid('Terminal settlement changed')
            settlements[locked['campaign']] = receipt
            write_json(Path(root) / 'registry.json', state)
        return receipt


def expert_bundle_identity(bundle_root):
    bundle_root = Path(bundle_root).resolve()
    bundle = load_json(bundle_root / 'bundle.json')
    spec = load_json(bundle_root / 'worker-spec.json')
    if bundle.get('schema') != 'avb.expert-bundle.v1' or digest(spec) != bundle['worker_spec_sha256']:
        raise Invalid('Expert bundle identity changed')
    rows = []
    for key in bundle['requests']:
        request = load_json(bundle_root / 'requests' / (key + '.json'))
        if (digest(request) != key or request['campaign'] != bundle['campaign']
                or request['worker_spec_sha256'] != digest(spec)
                or request['expert_identity_sha256'] != digest(spec['identity'])):
            raise Invalid('Expert request differs from its frozen bundle')
        rows.append({'request_id': key, 'sample_sha256': request['sample_sha256'],
                     'expert_identity_sha256': request['expert_identity_sha256']})
    if len({r['request_id'] for r in rows}) != len(rows) or not rows:
        raise Invalid('Expert bundle repeats or omits request identities')
    return {'bundle_sha256': file_hash(bundle_root / 'bundle.json'), 'campaign': bundle['campaign'],
            'worker_spec_sha256': digest(spec), 'requests': rows}, spec


def enroll_expert_bundle(root, bundle_root):
    from .campaign import controller_lock
    row, spec = expert_bundle_identity(bundle_root)
    with controller_lock(root):
        document = load_json(Path(root) / 'allocation.json')
        plan = document['plan']
        campaigns = load_json(Path(root) / 'registry.json')['campaigns']
        if row['campaign'] not in campaigns:
            raise Invalid('Expert bundle campaign is not in this allocation')
        known = {s['sha256'] for s in campaigns[row['campaign']]['samples']}
        if any(r['sample_sha256'] not in known for r in row['requests']):
            raise Invalid('Expert bundle introduced an unallocated sample')
        path = Path(root) / 'expert-registry.json'
        state = load_json(path) if path.exists() else {'bundles': {}}
        old = state['bundles'].get(row['bundle_sha256'])
        if old is not None:
            if old != row:
                raise Invalid('Registered expert bundle changed')
            return old
        combined = [r for b in state['bundles'].values() for r in b['requests']] + row['requests']
        if len(combined) > integer(plan['maximum_expert_jobs'], 'global expert job allowance', 1):
            raise LimitReached('Expert bundles exceed the single global job allowance')
        keys = [(r['sample_sha256'], r['expert_identity_sha256']) for r in combined]
        if len(keys) != len(set(keys)):
            raise Invalid('Duplicate same-input expert inference; reuse its sealed output')
        state['bundles'][row['bundle_sha256']] = row
        write_json(path, state)
        return row


def require_expert_enrolled(bundle_root, spec):
    variable = spec.get('authorization', {}).get('allocation_root_env')
    if not variable:
        return
    if not os.environ.get(variable):
        raise Invalid('Global expert allocation is unavailable')
    root = Path(os.environ[variable])
    check_execution_holds(root)
    document = load_json(root / 'allocation.json')
    if digest(document) != spec['authorization'].get('allocation_sha256'):
        raise Invalid('Expert allocation authorization changed')
    row, _ = expert_bundle_identity(bundle_root)
    registered = load_json(root / 'expert-registry.json')['bundles'].get(row['bundle_sha256'])
    if registered != row:
        raise Invalid('Expert bundle is not enrolled in the global allowance')
    campaign = load_json(root / 'registry.json')['campaigns'].get(row['campaign'])
    if campaign is None:
        raise Invalid('Expert campaign is not enrolled in the allocation')
    if campaign['mode'] == 'formal':
        formal_readiness(document, campaign.get('allocation_readiness'))
