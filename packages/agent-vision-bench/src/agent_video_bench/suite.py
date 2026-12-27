"""Configuration-driven preparation above the existing campaign and pipeline.

This module does not implement another agent loop, scheduler, scorer, or cloud
client. It composes the frozen public APIs and retains the complete denominator.
"""
from __future__ import annotations

from pathlib import Path

from .campaign import controller_lock, open_campaign, prepare
from .common import Invalid, NeedsReview, atomic_write, digest, file_hash, identifier, load_json, source_revision, write_json
from .pipeline import enrollment_mode, prepare_pipeline, pipeline_status, run_pipeline


def _file(path):
    if not isinstance(path, str):
        raise Invalid("Suite inputs must name explicit absolute files")
    p = Path(path)
    if (not p.is_absolute() or '..' in p.parts or not p.is_file()
            or any(x.is_symlink() for x in [p, *p.parents])):
        raise Invalid("Suite inputs must be regular files without symlinks")
    return {"path": str(p), "sha256": file_hash(p)}


def _inputs(plan, root):
    required = {'schema', 'name', 'execution_enabled', 'deadline_epoch', 'units'}
    if (not isinstance(plan, dict) or not required <= set(plan)
            or set(plan) - required - {'budget_enrollment'}
            or plan['schema'] != 'avb.suite-plan.v1'):
        raise Invalid("An explicit versioned suite plan is required")
    enrollment_mode(plan)
    identifier(plan['name'], 'suite name')
    if type(plan['execution_enabled']) is not bool:
        raise Invalid("An explicit suite execution gate is required")
    if type(plan['deadline_epoch']) not in (int, float) or not 0 < plan['deadline_epoch'] < float('inf'):
        raise Invalid("A finite suite deadline is required")
    units = plan['units']
    if not isinstance(units, list) or not units or len(units) > 128:
        raise Invalid("A suite requires one to 128 explicit units")
    bound, seen, modes = {}, set(), set()

    def bind(value):
        row = _file(value)
        if Path(row['path']).is_relative_to(root):
            raise Invalid("Suite inputs must be separate from its generated output")
        bound[row['path']] = row

    allowed = {'id', 'config', 'samples', 'trials', 'acceptance', 'experts', 'scorer_spec', 'annotations', 'backup'}
    for unit in units:
        if not isinstance(unit, dict) or set(unit) - allowed or not {'id', 'config', 'samples'} <= set(unit):
            raise Invalid("Unknown or missing suite unit fields")
        name = identifier(unit['id'], 'suite unit')
        if name in seen:
            raise Invalid("Duplicate suite unit")
        seen.add(name)
        for key in ('config', 'samples', 'trials', 'acceptance', 'scorer_spec', 'annotations'):
            if key in unit:
                bind(unit[key])
        config = load_json(unit['config'])
        modes.add(config.get('mode'))
        if config.get('schema') != 'avb.campaign.v1' or plan['deadline_epoch'] > config['deadline_epoch']:
            raise Invalid("Suite cannot replace a campaign contract or extend its window")
        if type(unit.get('backup', False)) is not bool:
            raise Invalid("Suite backup must be an explicit boolean")
        samples = load_json(unit['samples'])
        if not isinstance(samples, list) or not samples:
            raise Invalid("A suite sample list cannot be empty")
        for sample in samples:
            bind(sample)
        experts = unit.get('experts', [])
        if not isinstance(experts, list):
            raise Invalid("Experts must be an explicit list")
        expert_allowed = {'spec', 'placement', 'node_id', 'node_id_env', 'node_state_root_env',
                          'node_guard', 'original_campaign', 'original_results'}
        for expert in experts:
            if not isinstance(expert, dict) or set(expert) - expert_allowed:
                raise Invalid("Unknown expert deployment fields")
            bind(expert['spec'])
            if expert.get('placement') not in {'local', 'collect_only', 'reuse'}:
                raise Invalid("Explicit expert placement is required")
            if 'node_guard' in expert:
                bind(expert['node_guard'])
            if expert['placement'] == 'reuse':
                for field, names in [('original_campaign', ['locked.json', 'prediction-seal.json']),
                                     ('original_results', ['expert-seal.json'])]:
                    for filename in names:
                        bind(str(Path(expert[field]) / filename))
        if config['mode'] != 'synthetic' and (not experts or not {'scorer_spec', 'annotations'} <= set(unit)):
            raise Invalid("A real suite requires experts and independent scoring for every unit")
    if len(modes) != 1 or not modes <= {'synthetic', 'development', 'formal'}:
        raise Invalid("Keep synthetic, development, and formal suites separate")
    return bound


def _campaign_matches(path, unit):
    """Adopt only fully prepared, original non-paid artifacts after a crash."""
    if not (path / 'preparation.json').is_file():
        raise NeedsReview("Partial campaign preparation retained; inspect its original files")
    locked, _, _ = open_campaign(path, verify_inputs=True)
    config = load_json(unit['config'])
    # freeze_identity adds runtime fields; original explicit values must match.
    if any(locked['config'].get(k) != value for k, value in config.items()):
        raise Invalid("Prepared campaign differs from the suite recipe")
    if [row['path'] for row in locked['samples']] != [str(Path(p).resolve()) for p in load_json(unit['samples'])]:
        raise Invalid("Prepared campaign sample denominator changed")
    expected = load_json(unit['trials']) if 'trials' in unit else [
        {'sample_id': sample['id'], 'arm': arm, 'repeat': 0}
        for sample in locked['samples'] for arm in config['arms']]
    actual = [{key: row[key] for key in ('sample_id', 'arm', 'repeat')} for row in locked['trials']]
    if actual != expected:
        raise Invalid("Prepared trial denominator changed")
    return locked


def prepare_suite(root, plan):
    root = Path(root).absolute()
    if any(p.is_symlink() for p in [root, *root.parents]):
        raise Invalid("Suite output must not contain symlinks")
    bindings = _inputs(plan, root)
    intent = {'schema': 'avb.suite-preparation.v1', 'plan': plan, 'inputs': bindings,
              'source_revision': source_revision()}
    if root.exists() and any(root.iterdir()) and not (root / 'preparation-intent.json').is_file():
        raise Invalid("Use a new suite output or resume its original preparation")
    with controller_lock(root):
        write_json(root / 'preparation-intent.json', intent, immutable=True)
        if (root / 'suite.json').exists():
            return suite_status(root)
        pipeline_units, campaigns = [], []
        for unit in plan['units']:
            directory = root / 'units' / unit['id']
            campaign = directory / 'campaign'
            if campaign.exists():
                locked = _campaign_matches(campaign, unit)
            else:
                locked = prepare(campaign, load_json(unit['config']), load_json(unit['samples']),
                    load_json(unit['trials']) if 'trials' in unit else None, acceptance_path=unit.get('acceptance'))
            campaigns.append({'id': unit['id'], 'path': str(campaign), 'identity': locked['campaign'],
                              'inputs': len(locked['samples']), 'trials': len(locked['trials'])})
            experts = []
            for index, item in enumerate(unit.get('experts', [])):
                prefix = directory / ('expert-' + str(index))
                expert = {**item, 'imported': str(prefix.with_name(prefix.name + '-imported'))}
                if item['placement'] != 'reuse':
                    expert.update(bundle=str(prefix.with_name(prefix.name + '-inputs')),
                                  results=str(prefix.with_name(prefix.name + '-results')))
                experts.append(expert)
            row = {'id': unit['id'], 'campaign': str(campaign), 'experts': experts,
                   'evaluation': str(directory / 'evaluation'), 'report': str(directory / 'report.md')}
            row.update({key: unit[key] for key in ('scorer_spec', 'annotations') if key in unit})
            if unit.get('backup', False):
                row['backup'] = str(directory / 'campaign-backup')
            pipeline_units.append(row)
        pipeline_plan = {'schema': 'avb.pipeline-plan.v1', 'name': plan['name'],
                         'execution_enabled': plan['execution_enabled'], 'deadline_epoch': plan['deadline_epoch'],
                         'units': pipeline_units}
        if 'budget_enrollment' in plan:
            pipeline_plan['budget_enrollment'] = plan['budget_enrollment']
        write_json(root / 'pipeline-plan.json', pipeline_plan, immutable=True)
        pipeline_root = root / 'pipeline'
        if pipeline_root.exists():
            if not (pipeline_root / 'identity.json').is_file():
                raise NeedsReview("Partial pipeline preparation retained; inspect the original receipt")
            pipeline = pipeline_status(pipeline_root)
        else:
            pipeline = prepare_pipeline(pipeline_root, pipeline_plan)
        frozen = {'schema': 'avb.suite.v1', 'preparation_sha256': digest(intent),
                  'pipeline_sha256': pipeline['pipeline_sha256'], 'campaigns': campaigns,
                  'mode': load_json(plan['units'][0]['config'])['mode'],
                  'planned_inputs': sum(row['inputs'] for row in campaigns),
                  'planned_trials': sum(row['trials'] for row in campaigns),
                  'source_revision': source_revision(), 'automatic_paid_retry': False,
                  'cloud_lifecycle_actions': False}
        write_json(root / 'suite.json', frozen, immutable=True)
        write_json(root / 'identity.json', {'suite_sha256': digest(frozen)}, immutable=True)
    return suite_status(root)


def _open(root):
    root = Path(root).resolve()
    frozen = load_json(root / 'suite.json')
    intent = load_json(root / 'preparation-intent.json')
    if (digest(frozen) != load_json(root / 'identity.json')['suite_sha256']
            or digest(intent) != frozen['preparation_sha256'] or source_revision() != frozen['source_revision']):
        raise Invalid("Suite identity or runtime changed")
    if _inputs(intent['plan'], root) != intent['inputs']:
        raise Invalid("Frozen suite input changed")
    if pipeline_status(root / 'pipeline')['pipeline_sha256'] != frozen['pipeline_sha256']:
        raise Invalid("Suite pipeline identity changed")
    return root, frozen, intent


def suite_status(root):
    root, frozen, intent = _open(root)
    campaigns = []
    for row in frozen['campaigns']:
        locked, ledger, _ = open_campaign(row['path'], load_samples=False)
        if locked['campaign'] != row['identity']:
            raise Invalid("Suite campaign identity changed")
        campaigns.append({**row, 'status': ledger.summary()})
    return {'suite_sha256': digest(frozen), 'mode': frozen['mode'],
            'execution_enabled': intent['plan']['execution_enabled'],
            'planned_inputs': frozen['planned_inputs'], 'planned_trials': frozen['planned_trials'],
            'campaigns': campaigns, 'pipeline': pipeline_status(root / 'pipeline'),
            'status_query_model_requests': 0, 'cloud_lifecycle_actions': 0}


async def run_suite(root):
    import os
    root, frozen, intent = _open(root)
    if not intent['plan']['execution_enabled']:
        raise Invalid("Suite is disabled")
    # The complete input/order remains frozen in one suite. Sequential units
    # reserve only their next cap, after the predecessor is delivered/settled;
    # the default still reserves every campaign before the first paid stage.
    sequential = enrollment_mode(intent['plan']) == 'sequential_units'
    pending_allocations = {}
    for row in frozen['campaigns']:
        locked, _, _ = open_campaign(row['path'], load_samples=False)
        if frozen['mode'] != 'synthetic':
            from .allocation import enroll
            variable = locked['config'].get('authorization', {}).get('allocation_root_env')
            if not variable or not os.environ.get(variable):
                raise Invalid("Real suites require their existing allocation deployment handle")
            if sequential:
                pending_allocations.setdefault(os.environ[variable], []).append(row['path'])
            else:
                enroll(os.environ[variable], row['path'])
    if sequential and pending_allocations:
        from .allocation import preview_enrollment
        if len(pending_allocations) != 1:
            raise Invalid('A sequential suite must share one total allocation')
        for allocation, paths in pending_allocations.items():
            preview_enrollment(allocation, paths)
    await run_pipeline(root / 'pipeline')
    result = suite_status(root)
    result['needs_review'] = result['pipeline'].get('needs_review', True)
    if not result['needs_review']:
        result['report'] = report_suite(root)
    return result


def report_suite(root):
    """Collect original aggregates; do not average incompatible protocol scores."""
    from .pipeline import _open as open_pipeline, _evidence
    root, frozen, _ = _open(root)
    pipeline_root, pipeline = open_pipeline(root / 'pipeline')
    evaluated = []
    aggregates = []
    cohort_aggregates = []
    for stage in pipeline['stages']:
        if stage['kind'] != 'evaluate':
            continue
        path = pipeline_root / 'stages' / stage['id'] / 'receipt.json'
        if not path.is_file():
            raise NeedsReview("Every planned unit must be scored before a suite report is produced")
        receipt = load_json(path)
        if receipt['stage_sha256'] != digest(stage) or receipt['evidence'] != _evidence(stage):
            raise Invalid("Suite scoring evidence changed")
        file = Path(stage['arguments']['output']) / 'evaluation.json'
        result = load_json(file)
        evaluated.append({'unit': stage['unit'], 'campaign': result['campaign'],
                          'evaluation_sha256': file_hash(file), 'planned_outputs': result['planned_trials'],
                          'failed_outputs': result.get('failed_trials', result['planned_trials'] - result.get('valid_trials', 0)),
                          'synthetic': result['synthetic'],
                          'result_kind': result.get('result_kind', 'engineering')})
        aggregates.extend({'unit': stage['unit'], **row} for row in result.get('scores', {}).get('aggregates', []))
        cohort_aggregates.extend({'unit': stage['unit'], **row}
                                 for row in result.get('scores', {}).get('cohort_aggregates', []))
    result = {'schema': 'avb.suite-results.v1', 'suite_sha256': digest(frozen), 'mode': frozen['mode'],
              'units': evaluated, 'planned_inputs': frozen['planned_inputs'],
              'planned_agent_trials': frozen['planned_trials'],
              'planned_outputs': sum(row['planned_outputs'] for row in evaluated),
              'failed_outputs': sum(row['failed_outputs'] for row in evaluated),
              'aggregates': aggregates, 'cohort_aggregates': cohort_aggregates,
              'cross_protocol_average': None,
              'automatic_scientific_claim': False}
    write_json(root / 'results.json', result, immutable=True)
    lines = ['# Agent Video Vision Bench suite', '', f"Mode: {frozen['mode']}", '',
             f"Planned complete inputs: {result['planned_inputs']}; Agent trials: {result['planned_agent_trials']}; "
             f"all outputs including experts: {result['planned_outputs']}; failed outputs: {result['failed_outputs']}.", '']
    if frozen['mode'] == 'synthetic':
        lines += ['Synthetic engineering validation. No real-model performance claim.', '']
    elif frozen['mode'] == 'development':
        lines += ['Development results. Not sealed confirmation evidence.', '']
    if aggregates:
        lines += ['| Unit | Protocol | Arm | Repeat | Metric | Original aggregate | Denominator |',
                  '|---|---|---|---:|---|---:|---:|']
        for row in aggregates:
            lines.append(f"| {row['unit']} | {row['task_id']} | {row['arm']} | {row['repeat']} | "
                         f"{row['metric']} | {row['value']:.6g} | {row['denominator']} |")
        lines += ['', 'Protocol aggregates retain their original scorer definitions. No cross-protocol average is computed.',
                  'Source-cluster uncertainty, exposure review, and expert health checks remain required for scientific claims.']
    if cohort_aggregates:
        lines += ['', 'Cohorts are scored independently with the original protocol aggregation. '
                  'Official-audit includes project-exposed sources and is not new confirmation evidence.', '',
                  '| Unit | Cohort | Protocol | Arm | Repeat | Metric | Original aggregate | Denominator |',
                  '|---|---|---|---|---:|---|---:|---:|']
        for row in cohort_aggregates:
            lines.append(f"| {row['unit']} | {row['split']} | {row['task_id']} | {row['arm']} | "
                         f"{row['repeat']} | {row['metric']} | {row['value']:.6g} | {row['denominator']} |")
    atomic_write(root / 'report.md', '\n'.join(lines) + '\n', immutable=True)
    return {'results_sha256': file_hash(root / 'results.json'), 'report_sha256': file_hash(root / 'report.md'),
            'planned_outputs': result['planned_outputs'], 'failed_outputs': result['failed_outputs']}
