"""Immutable, disjoint suite assignments above the existing per-node runners.

Nodes never share SQLite or clone an allocation registry. A coordinator fixes
the complete denominator and escrows each shard's maximum API exposure. Each
shard then uses an ordinary local allocation, suite, ledger and expert guard.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from .common import Invalid, digest, file_hash, identifier, integer, load_json, write_json
from .tasks import TASKS


def scientific_conditions(config):
    """Deployment slots and disk headroom do not change an episode's budget."""
    operational_limits = {'campaign_usd_micros', 'api_concurrency', 'cpu_concurrency',
                          'controller_min_free_bytes'}
    return {**{key: config.get(key) for key in ('generation', 'harness', 'input_staging',
                'causal_workspace_storage', 'learned_vision_tools_allowed', 'training_enabled')},
            'provider': {key: config['provider'].get(key) for key in ('model', 'accepted_returned_models')},
            'limits': {key: value for key, value in config['limits'].items() if key not in operational_limits}}


def trial_key(trial):
    identifier(trial.get('sample_sha256'), 'fleet sample')
    if trial.get('arm') not in {'native', 'one_pass'}:
        raise Invalid('Fleet trials must retain their native or one-pass arm')
    integer(trial.get('repeat'), 'fleet repeat')
    return trial['sample_sha256'], trial['arm'], trial['repeat']


def validate_plan(plan):
    if (plan.get('schema') not in {'avb.fleet-plan.v1', 'avb.fleet-plan.v2'}
            or plan.get('approved_by') != 'operator' or not plan.get('authorization_reference')
            or not isinstance(plan.get('model'), str) or not plan['model']
            or type(plan.get('execution_enabled')) is not bool
            or plan.get('automatic_shutdown') is not False):
        raise Invalid('An explicitly authorized, finite fleet plan is required')
    for key in ('source_manifest_sha256', 'science_sha256'):
        identifier(plan.get(key), key)
    if type(plan.get('deadline_epoch')) not in (int, float) or not 0 < plan['deadline_epoch'] < float('inf'):
        raise Invalid('Fleet work requires a finite absolute deadline')
    for key in ('api_cap_usd_micros', 'episode_usd_micros', 'expected_inputs', 'expected_trials'):
        integer(plan.get(key), key, 1)
    integer(plan.get('development_reserve_usd_micros'), 'retained development exposure')
    samples = plan.get('samples')
    trials = plan.get('trials')
    nodes = plan.get('nodes')
    if not isinstance(samples, list) or not isinstance(trials, list) or not isinstance(nodes, list) or not 1 <= len(nodes) <= 3:
        raise Invalid('An explicit complete matrix and at most three nodes are required')
    if plan['schema'] == 'avb.fleet-plan.v2':
        from .operating_scope import validate_input_length_policy
        validate_input_length_policy(plan.get('input_length_policy'), {s['task_id'] for s in samples})
    elif 'input_length_policy' in plan:
        raise Invalid('Duration-aware fleet plans must use v2 to fail closed on old runtimes')
    by_sample = {}
    for sample in samples:
        if (set(sample) != {'id', 'sha256', 'task_id', 'source_family', 'split'}
                or sample['task_id'] not in TASKS):
            raise Invalid('Unexpected fleet sample metadata')
        for key in ('id', 'sha256', 'source_family'):
            identifier(sample[key], key)
        if sample['split'] not in {'official-audit', 'sealed-confirmation'}:
            raise Invalid('Fleet matrix is formal only; retain the frozen cohorts')
        if sample['sha256'] in by_sample:
            raise Invalid('Duplicate input in the fleet denominator')
        by_sample[sample['sha256']] = sample
    if len(by_sample) != plan['expected_inputs'] or len({r['id'] for r in samples}) != len(samples):
        raise Invalid('Fleet input denominator changed')
    expected = [trial_key(row) for row in trials]
    if len(expected) != len(set(expected)) or len(expected) != plan['expected_trials']:
        raise Invalid('Duplicate or missing fleet trial')
    if any(key[0] not in by_sample for key in expected):
        raise Invalid('Fleet trial references an unplanned input')
    if {k[0] for k in expected if k[1:] == ('native', 0)} != set(by_sample):
        raise Invalid('Every input requires exactly one primary native episode')
    owners, assigned, unit_ids, caps, node_ids = {}, [], set(), 0, set()
    for node in nodes:
        identifier(node.get('id'), 'logical node')
        if node['id'] in node_ids:
            raise Invalid('Duplicate logical node')
        node_ids.add(node['id'])
        integer(node.get('api_cap_usd_micros'), 'node escrow', 1)
        if not isinstance(node.get('units'), list) or not node['units']:
            raise Invalid('Each node requires a nonempty explicit unit assignment')
        node_keys, node_samples = [], set()
        for unit in node['units']:
            identifier(unit.get('id'), 'fleet unit')
            if unit['id'] in unit_ids:
                raise Invalid('A unit may have only one node owner')
            unit_ids.add(unit['id'])
            if not isinstance(unit.get('trials'), list) or not unit['trials']:
                raise Invalid('Every assigned unit requires explicit trials')
            keys = [trial_key(row) for row in unit['trials']]
            members = set(unit.get('samples', []))
            if len(members) != len(unit.get('samples', [])) or members != {key[0] for key in keys}:
                raise Invalid('Unit trials and complete input members differ')
            if any(sha not in by_sample or sha in owners for sha in members):
                raise Invalid('An input cannot be absent or assigned to two units')
            owners.update({sha: node['id'] for sha in members})
            node_samples.update(members)
            node_keys.extend(keys)
        if node['api_cap_usd_micros'] != len(node_keys) * plan['episode_usd_micros']:
            raise Invalid('Escrow must cover exactly the frozen per-episode maxima')
        # Keep clean/final pairs on a single owner; ordinary source families
        # may span protocols but never cross project development/confirmation.
        flow = Counter(by_sample[sha]['source_family'] for sha in node_samples
                       if by_sample[sha]['task_id'] == 'V05')
        if any(count != 2 for count in flow.values()):
            raise Invalid('Complete paired Sintel renderings must share a node')
        assigned.extend(node_keys)
        caps += node['api_cap_usd_micros']
    if len(assigned) != len(set(assigned)) or set(assigned) != set(expected) or set(owners) != set(by_sample):
        raise Invalid('Node assignments must cover the exact matrix once')
    if caps + plan['development_reserve_usd_micros'] > plan['api_cap_usd_micros']:
        raise Invalid('Node escrows and retained development exceed the fleet envelope')
    return plan


def prepare(root, plan):
    from .campaign import controller_lock
    validate_plan(plan)
    root = Path(root).absolute()
    if any(p.is_symlink() for p in [root, *root.parents]):
        raise Invalid('Fleet state must be an independent ordinary directory')
    with controller_lock(root):
        write_json(root / 'plan.json', plan, immutable=True)
        identity = {'schema': 'avb.fleet-identity.v1', 'plan_sha256': digest(plan),
                    'inputs': plan['expected_inputs'], 'trials': plan['expected_trials'],
                    'nodes': [n['id'] for n in plan['nodes']], 'new_model_requests': 0}
        write_json(root / 'identity.json', identity, immutable=True)
    return identity


def status(root):
    root = Path(root)
    plan = validate_plan(load_json(root / 'plan.json'))
    if load_json(root / 'identity.json')['plan_sha256'] != digest(plan):
        raise Invalid('Coordinator identity changed')
    rows = []
    for node in plan['nodes']:
        path = root / 'bindings' / (node['id'] + '.json')
        binding = load_json(path) if path.exists() else None
        if binding is not None and (binding['plan_sha256'] != digest(plan) or binding['node_id'] != node['id']):
            raise Invalid('Node binding belongs to another coordinator')
        rows.append({'node_id': node['id'], 'units': len(node['units']),
                     'inputs': sum(len(unit['samples']) for unit in node['units']),
                     'trials': sum(len(unit['trials']) for unit in node['units']),
                     'api_cap_usd_micros': node['api_cap_usd_micros'],
                     'suite_bound': binding is not None})
    return {'plan_sha256': digest(plan), 'execution_enabled': plan['execution_enabled'],
            'expected_inputs': plan['expected_inputs'], 'expected_trials': plan['expected_trials'],
            'api_cap_usd_micros': plan['api_cap_usd_micros'], 'nodes': rows,
            'runtime_ready': all(row['suite_bound'] for row in rows), 'new_model_requests': 0}


def bind_node(root, node_id, suite_root):
    from .campaign import controller_lock
    root = Path(root)
    plan = validate_plan(load_json(root / 'plan.json'))
    result = validate_node_suite(plan, node_id, suite_root)
    with controller_lock(root):
        write_json(root / 'bindings' / (node_id + '.json'), result, immutable=True)
    return result


def validate_node_suite(plan, node_id, suite_root):
    """Bind the assigned scientific keys to actual frozen local campaigns."""
    validate_plan(plan)
    matches = [row for row in plan['nodes'] if row['id'] == node_id]
    if len(matches) != 1:
        raise Invalid('Unassigned node')
    node = matches[0]
    root = Path(suite_root)
    suite = load_json(root / 'suite.json')
    if (suite['mode'] != 'formal' or digest(suite) != load_json(root / 'identity.json')['suite_sha256']):
        raise Invalid('Fleet requires the original complete formal suite identity')
    expected = {unit['id']: unit for unit in node['units']}
    if {row['id'] for row in suite['campaigns']} != set(expected) or len(suite['campaigns']) != len(expected):
        raise Invalid('Node suite does not match its unique unit assignment')
    actual, inputs, cap, bindings = [], set(), 0, []
    for row in suite['campaigns']:
        path = Path(row['path']) / 'locked.json'
        locked = load_json(path)
        config = locked['config']
        if (locked['campaign'] != row['identity'] or config['mode'] != 'formal'
                or config['provider']['model'] != plan['model']
                or config['limits']['episode_usd_micros'] != plan['episode_usd_micros']
                or digest(scientific_conditions(config)) != plan['science_sha256']
                or config.get('fleet_assignment') != {'plan_sha256': digest(plan), 'node_id': node_id}
                or config['deadline_epoch'] != plan['deadline_epoch']):
            raise Invalid('Frozen campaign differs from its fleet assignment')
        keys = [trial_key(t) for t in locked['trials']]
        unit = expected[row['id']]
        if sorted(keys) != sorted(trial_key(t) for t in unit['trials']):
            raise Invalid('Node campaign omitted or duplicated a scientific trial')
        if {s['sha256'] for s in locked['samples']} != set(unit['samples']):
            raise Invalid('Node campaign input identity changed')
        if plan['schema'] == 'avb.fleet-plan.v2':
            from .operating_scope import validate_new_input_lengths
            validate_new_input_lengths(locked, plan['input_length_policy'])
        actual.extend(keys)
        inputs.update(s['sha256'] for s in locked['samples'])
        cap += config['limits']['campaign_usd_micros']
        bindings.append({'path': str(path.parent), 'identity': locked['campaign'],
                         'locked_sha256': file_hash(path)})
    if (cap != node['api_cap_usd_micros'] or len(actual) != suite['planned_trials']
            or len(inputs) != suite['planned_inputs']):
        raise Invalid('Node suite count or API escrow changed')
    return {'schema': 'avb.fleet-node-binding.v1', 'node_id': node_id,
            'plan_sha256': digest(plan), 'suite_sha256': digest(suite),
            'inputs': len(inputs), 'trials': len(actual), 'api_cap_usd_micros': cap,
            'campaigns': bindings, 'new_model_requests': 0}
