"""Owner-approved input reduction inside the original total session allowance."""
from pathlib import Path
import re
from statistics import median

from .common import Invalid, digest, finite, integer, load_json, write_json


# These protocols have source timestamps (or a source seqinfo frame rate).
# V01/V02/V04/V05 currently use nominal/index clocks, never measured seconds.
DURATION_MEASUREMENTS = {
    'V03': 'timestamp_span_plus_median_step',
    'V06': 'timestamp_span_plus_median_step',
    'V07': 'timestamp_span_plus_median_step',
    'V08': 'timestamp_span_plus_median_step',
    'V09': 'public_input_duration',
}


def validate_input_length_policy(policy, protocols):
    """A reproducible task-specific bound, without interpreting index clocks."""
    if not isinstance(policy, dict) or set(policy) != {
            'maximum_input_frames', 'protocol_maximum_input_frames', 'protocol_duration_limits'}:
        raise Invalid('An exact complete-input length policy is required')
    maximum = integer(policy['maximum_input_frames'], 'complete-input frame limit', 1)
    frames, durations = policy['protocol_maximum_input_frames'], policy['protocol_duration_limits']
    if not isinstance(frames, dict) or set(frames) != set(protocols):
        raise Invalid('Specify a complete-input frame limit for every protocol')
    for task, limit in frames.items():
        integer(limit, task + ' complete-input frame limit', 1, maximum)
    if not isinstance(durations, dict) or not durations or not set(durations) <= set(protocols):
        raise Invalid('Explicit duration bounds must refer to retained protocols')
    for task, rule in durations.items():
        if (task not in DURATION_MEASUREMENTS or not isinstance(rule, dict)
                or set(rule) != {'maximum_seconds', 'measurement'}
                or rule['measurement'] != DURATION_MEASUREMENTS[task]):
            raise Invalid('A nominal/index clock cannot certify source duration')
        if finite(rule['maximum_seconds'], task + ' duration limit') <= 0:
            raise Invalid('Duration limits must be positive')
    return policy


def input_length_decision(manifest, plan):
    """Only public metadata; the complete input is either kept or deferred."""
    task = manifest['task_id']
    count = len(manifest['frames'])
    limit = plan.get('protocol_maximum_input_frames', {}).get(task, plan.get('maximum_input_frames'))
    rule = plan.get('protocol_duration_limits', {}).get(task)
    duration = None
    if rule is not None:
        if (task not in DURATION_MEASUREMENTS
                or rule.get('measurement') != DURATION_MEASUREMENTS[task]):
            raise Invalid('A nominal/index clock cannot certify source duration')
        times = [finite(frame['timestamp_s'], 'input timestamp') for frame in manifest['frames']]
        if len(times) < 2 or times[0] < 0 or any(b <= a for a, b in zip(times, times[1:])):
            raise Invalid('Duration needs a complete strictly increasing timeline')
        if rule['measurement'] == 'public_input_duration':
            duration = finite(manifest['inputs'].get('duration_s'), 'public input duration')
            if duration <= times[-1]:
                raise Invalid('Public duration must include the complete last frame')
        else:
            duration = times[-1] - times[0] + median(b - a for a, b in zip(times, times[1:]))
        finite(duration, 'measured duration')
    reasons = []
    if limit is not None and count > limit:
        reasons.append('complete_input_exceeds_frame_limit')
    # One nanosecond absorbs binary floating-point roundoff, not a frame.
    if rule is not None and duration > rule['maximum_seconds'] + 1e-9:
        reasons.append('complete_input_exceeds_duration_limit')
    return {'frames': count, 'maximum_frames': limit, 'duration_s': duration,
            'maximum_seconds': rule['maximum_seconds'] if rule else None,
            'measurement': rule['measurement'] if rule else None,
            'eligible': not reasons, 'reasons': reasons}


def validate_scope_amendment(document, amendment):
    fields = {'schema', 'allocation_sha256', 'approved_by', 'authorization_reference',
              'original_manifest_sha256', 'revised_manifest_sha256', 'maximum_input_frames',
              'formal_input_targets', 'formal_inputs', 'formal_agent_sessions',
              'shared_development_agent_sessions', 'maximum_agent_sessions', 'rationale'}
    original = document['plan']
    if (set(amendment) != fields or amendment['schema'] != 'avb.operating-scope.v1'
            or amendment['allocation_sha256'] != digest(document)
            or amendment['approved_by'] != 'operator'
            or not amendment['authorization_reference'] or not amendment['rationale']):
        raise Invalid('An exact allocation and explicit scope authorization are required')
    for key in ['original_manifest_sha256', 'revised_manifest_sha256']:
        if not isinstance(amendment[key], str) or re.fullmatch(r'[0-9a-f]{64}', amendment[key]) is None:
            raise Invalid('Bind both original and revised complete member manifests')
    for key in ['maximum_input_frames', 'formal_inputs', 'formal_agent_sessions',
                'shared_development_agent_sessions', 'maximum_agent_sessions']:
        integer(amendment[key], key, 1)
    targets = amendment['formal_input_targets']
    if not isinstance(targets, dict) or set(targets) != set(original['formal_input_targets']):
        raise Invalid('A scope reduction must retain every original protocol')
    for task, count in targets.items():
        integer(count, task + ' formal inputs', 1)
        if count > original['formal_input_targets'][task]:
            raise Invalid('A scope reduction cannot add formal inputs')
    if (sum(targets.values()) != amendment['formal_inputs'] or targets.get('V05', 0) % 2
            or not amendment['formal_inputs'] <= amendment['formal_agent_sessions'] <= original['formal_agent_sessions']
            or amendment['maximum_agent_sessions'] != original['maximum_agent_sessions']
            or amendment['formal_agent_sessions'] + amendment['shared_development_agent_sessions'] != original['maximum_agent_sessions']):
        raise Invalid('Phase redistribution must retain the original total session allowance and complete source pairs')
    return amendment


def effective_scope_plan(root, document=None, state=None):
    root = Path(root)
    document = document if document is not None else load_json(root / 'allocation.json')
    state = state if state is not None else load_json(root / 'registry.json')
    binding = state.get('scope_amendment_sha256')
    plan = dict(document['plan'])
    if binding is None:
        if state.get('scope_followups'):
            raise Invalid('A follow-up scope requires its preserved initial amendment')
        return plan
    amendment = load_json(root / 'scope-amendment.json')
    validate_scope_amendment(document, amendment)
    if digest(amendment) != binding:
        raise Invalid('The approved scope amendment changed')
    for key in ['formal_input_targets', 'formal_inputs', 'formal_agent_sessions',
                'shared_development_agent_sessions', 'maximum_agent_sessions', 'maximum_input_frames']:
        plan[key] = amendment[key]
    previous_manifest = amendment['revised_manifest_sha256']
    followups = state.get('scope_followups', [])
    if not isinstance(followups, list):
        raise Invalid('Scope follow-ups must be an ordered immutable chain')
    for row in followups:
        if not isinstance(row, dict) or set(row) != {'sha256', 'file'}:
            raise Invalid('Every scope follow-up needs an exact file and identity')
        identity = row['sha256']
        if not isinstance(identity, str) or re.fullmatch(r'[0-9a-f]{64}', identity) is None:
            raise Invalid('Invalid scope follow-up identity')
        expected = 'scope-amendments/' + identity + '.json'
        if row['file'] != expected:
            raise Invalid('Scope follow-up path differs from its identity')
        path = root / expected
        if path.is_symlink() or path.parent.is_symlink():
            raise Invalid('Scope amendments cannot follow symlinks')
        following = load_json(path)
        if digest(following) != identity:
            raise Invalid('A preserved scope follow-up changed')
        validate_followup_scope(document, plan, binding, previous_manifest, following)
        plan.update({key: following[key] for key in [
            'formal_input_targets', 'formal_inputs', 'formal_agent_sessions',
            'shared_development_agent_sessions', 'maximum_agent_sessions',
            'maximum_input_frames', 'protocol_maximum_input_frames']})
        if 'protocol_duration_limits' in following:
            plan['protocol_duration_limits'] = following['protocol_duration_limits']
        binding, previous_manifest = identity, following['revised_manifest_sha256']
    return plan


def validate_new_input_lengths(locked, plan):
    """Apply the new limit to new campaigns; preserve historical long trials."""
    maximum = plan.get('maximum_input_frames')
    if maximum is None and not plan.get('protocol_duration_limits'):
        return
    for reference in locked['samples']:
        manifest = load_json(reference['path'])
        if digest(manifest) != reference['sha256']:
            raise Invalid('An input changed before scope validation')
        decision = input_length_decision(manifest, plan)
        if not decision['eligible']:
            kind = 'frame limit' if 'complete_input_exceeds_frame_limit' in decision['reasons'] else 'duration limit'
            raise Invalid('A new campaign input exceeds the approved complete-video ' + kind)


def amend_scope(root, amendment):
    from .allocation import _validate_scope
    from .campaign import controller_lock
    root = Path(root)
    with controller_lock(root):
        document = load_json(root / 'allocation.json')
        validate_scope_amendment(document, amendment)
        state = load_json(root / 'registry.json')
        binding = digest(amendment)
        if state.get('scope_amendment_sha256') not in (None, binding):
            raise Invalid('A different input scope is already registered')
        plan = {**document['plan'], **{key: amendment[key] for key in [
            'formal_input_targets', 'formal_inputs', 'formal_agent_sessions',
            'shared_development_agent_sessions', 'maximum_agent_sessions']}}
        _validate_scope(plan, list(state['campaigns'].values()))
        write_json(root / 'scope-amendment.json', amendment, immutable=True)
        state['scope_amendment_sha256'] = binding
        write_json(root / 'registry.json', state)
    return {'allocation_sha256': digest(document), 'scope_amendment_sha256': binding,
            'formal_inputs': amendment['formal_inputs'],
            'formal_agent_sessions': amendment['formal_agent_sessions'],
            'development_session_allowance': amendment['shared_development_agent_sessions'],
            'maximum_agent_sessions': amendment['maximum_agent_sessions'],
            'new_sessions': 0, 'new_model_requests': 0, 'holds_released': 0}


def validate_followup_scope(document, previous, previous_identity, previous_manifest, amendment):
    """A subsequent pre-formal reduction may leave capacity unassigned."""
    fields = {'schema', 'allocation_sha256', 'approved_by', 'authorization_reference',
              'previous_scope_sha256', 'previous_manifest_sha256', 'revised_manifest_sha256',
              'maximum_input_frames', 'protocol_maximum_input_frames', 'formal_input_targets',
              'formal_inputs', 'formal_agent_sessions', 'shared_development_agent_sessions',
              'maximum_agent_sessions', 'rationale'}
    version = amendment.get('schema')
    if version == 'avb.operating-scope-followup.v2':
        fields.add('protocol_duration_limits')
    if (set(amendment) != fields or version not in {'avb.operating-scope-followup.v1', 'avb.operating-scope-followup.v2'}
            or amendment['allocation_sha256'] != digest(document)
            or amendment['approved_by'] != 'operator'
            or not amendment['authorization_reference'] or not amendment['rationale']
            or amendment['previous_scope_sha256'] != previous_identity
            or amendment['previous_manifest_sha256'] != previous_manifest):
        raise Invalid('A scope follow-up must bind its exact predecessor and explicit authorization')
    identity = amendment['revised_manifest_sha256']
    if not isinstance(identity, str) or re.fullmatch(r'[0-9a-f]{64}', identity) is None:
        raise Invalid('A scope follow-up must bind the revised complete member manifest')
    for key in ['maximum_input_frames', 'formal_inputs', 'formal_agent_sessions',
                'shared_development_agent_sessions', 'maximum_agent_sessions']:
        integer(amendment[key], key, 1)
    targets = amendment['formal_input_targets']
    limits = amendment['protocol_maximum_input_frames']
    if (not isinstance(targets, dict) or set(targets) != set(previous['formal_input_targets'])
            or not isinstance(limits, dict) or set(limits) != set(targets)):
        raise Invalid('Retain every protocol and specify its complete-input length bound')
    for task, count in targets.items():
        integer(count, task + ' formal inputs', 1)
        integer(limits[task], task + ' complete-input frame limit', 1)
        earlier_limit = previous.get('protocol_maximum_input_frames', {}).get(task, previous['maximum_input_frames'])
        if (count > previous['formal_input_targets'][task] or limits[task] > earlier_limit
                or limits[task] > amendment['maximum_input_frames']):
            raise Invalid('A follow-up cannot increase protocol scope or its length bounds')
    if (amendment['maximum_input_frames'] > previous['maximum_input_frames']
            or sum(targets.values()) != amendment['formal_inputs'] or targets.get('V05', 0) % 2
            or not amendment['formal_inputs'] <= amendment['formal_agent_sessions'] <= previous['formal_agent_sessions']
            or amendment['shared_development_agent_sessions'] > previous['shared_development_agent_sessions']
            or amendment['maximum_agent_sessions'] != previous['maximum_agent_sessions']
            or amendment['formal_agent_sessions'] + amendment['shared_development_agent_sessions'] > amendment['maximum_agent_sessions']):
        raise Invalid('A follow-up only reduces formal scope; spare places do not add development work')
    if version == 'avb.operating-scope-followup.v2':
        validate_input_length_policy({key: amendment[key] for key in (
            'maximum_input_frames', 'protocol_maximum_input_frames', 'protocol_duration_limits')}, targets)
    earlier_durations = previous.get('protocol_duration_limits', {})
    current_durations = amendment.get('protocol_duration_limits', {})
    for task, rule in earlier_durations.items():
        if (task not in current_durations or current_durations[task]['measurement'] != rule['measurement']
                or current_durations[task]['maximum_seconds'] > rule['maximum_seconds']):
            raise Invalid('A follow-up cannot remove, reinterpret or loosen a duration limit')
    return amendment


def amend_followup_scope(root, amendment):
    """Append an authorized reduction without rewriting the first amendment."""
    from .allocation import _validate_scope
    from .campaign import controller_lock
    root = Path(root)
    with controller_lock(root):
        document = load_json(root / 'allocation.json')
        state = load_json(root / 'registry.json')
        previous = effective_scope_plan(root, document, state)
        first = state.get('scope_amendment_sha256')
        if first is None:
            raise Invalid('Register the initial approved scope before a follow-up')
        identity = digest(amendment)
        chain = state.get('scope_followups', [])
        if chain and chain[-1]['sha256'] == identity:
            # effective_scope_plan already checked all preserved file bytes.
            pass
        else:
            if any(row['sha256'] == identity for row in chain):
                raise Invalid('An older scope cannot replace the latest approved reduction')
            if any(row['mode'] == 'formal' for row in state['campaigns'].values()):
                raise Invalid('Scope cannot change after formal enrollment')
            if chain:
                predecessor = load_json(root / chain[-1]['file'])
                previous_identity = chain[-1]['sha256']
            else:
                predecessor = load_json(root / 'scope-amendment.json')
                previous_identity = first
            validate_followup_scope(document, previous, previous_identity,
                                    predecessor['revised_manifest_sha256'], amendment)
            revised = {**previous, **{key: amendment[key] for key in [
                'formal_input_targets', 'formal_inputs', 'formal_agent_sessions',
                'shared_development_agent_sessions', 'maximum_agent_sessions',
                'maximum_input_frames', 'protocol_maximum_input_frames']}}
            if 'protocol_duration_limits' in amendment:
                revised['protocol_duration_limits'] = amendment['protocol_duration_limits']
            _validate_scope(revised, list(state['campaigns'].values()))
            relative = 'scope-amendments/' + identity + '.json'
            path = root / relative
            if path.is_symlink() or path.parent.is_symlink():
                raise Invalid('Scope amendments cannot follow symlinks')
            write_json(path, amendment, immutable=True)
            state['scope_followups'] = [*chain, {'sha256': identity, 'file': relative}]
            write_json(root / 'registry.json', state)
    return {'allocation_sha256': digest(document), 'scope_followup_sha256': identity,
            'initial_scope_amendment_sha256': first, 'formal_inputs': amendment['formal_inputs'],
            'formal_agent_sessions': amendment['formal_agent_sessions'],
            'development_session_allowance': amendment['shared_development_agent_sessions'],
            'maximum_agent_sessions': amendment['maximum_agent_sessions'],
            'unassigned_session_capacity': amendment['maximum_agent_sessions'] - amendment['formal_agent_sessions'] - amendment['shared_development_agent_sessions'],
            'new_sessions': 0, 'new_model_requests': 0, 'holds_released': 0}
