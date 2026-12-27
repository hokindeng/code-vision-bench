"""Evidence-based per-protocol qualification; never an inference/approval gate release.

A syntax check, file inventory, fixture result or successful load cannot turn
into real-development acceptance. Full paired native/one_pass/E1 predictions,
reconciled usage, independent evaluation and frozen pipeline receipts are needed.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .common import Invalid, NeedsReview, digest, file_hash, integer, load_artifact_json, load_json, write_json
from .tasks import TASKS


def qualify(plan):
    from .evaluation import combined_members, verified_seal
    from .manifest import Sample
    from .pipeline import _evidence, _open
    if plan.get('schema') != 'avb.qualification-plan.v1':
        raise Invalid('Explicit qualification plan required')
    requirements = plan.get('protocols')
    if not isinstance(requirements, dict) or not requirements or set(requirements) - set(TASKS):
        raise Invalid('Explicit protocol qualification requirements required')
    for task, row in requirements.items():
        integer(row.get('minimum_complete_frames'), task + ' complete-frame requirement', 1)
        integer(row.get('minimum_paired_inputs'), task + ' paired-input requirement', 1)
    expected_model = plan.get('expected_model')
    if not isinstance(expected_model, str) or not expected_model:
        raise Invalid('Exact intended model service identity required')
    pipelines = plan.get('pipelines')
    if not isinstance(pipelines, list) or len(pipelines) != len(set(pipelines)):
        raise Invalid('Distinct explicitly nominated pipeline paths required')
    observed, blockers, pipeline_rows, seen = defaultdict(list), [], [], set()
    for path in pipelines:
        try:
            root, frozen = _open(path)
            verified = set()
            for stage in frozen['stages']:
                receipt_path = root / 'stages' / stage['id'] / 'receipt.json'
                if not receipt_path.is_file():
                    continue
                receipt = load_artifact_json(receipt_path)
                if (receipt.get('stage_sha256') != digest(stage)
                        or receipt.get('evidence') != _evidence(stage)
                        or any(dep not in verified for dep in stage['depends_on'])):
                    raise Invalid('Qualification stage evidence changed or has incomplete dependencies')
                verified.add(stage['id'])
            pipeline_rows.append({'pipeline_sha256': digest(frozen), 'verified_stages': len(verified),
                                  'planned_stages': len(frozen['stages'])})
            for stage in frozen['stages']:
                if stage['kind'] != 'evaluate' or stage['id'] not in verified:
                    continue
                args = stage['arguments']
                locked, sealed = verified_seal(args['campaign'])
                if locked['campaign'] in seen:
                    raise Invalid('Qualification cannot double-count an existing campaign')
                seen.add(locked['campaign'])
                evaluation = load_json(Path(args['output']) / 'evaluation.json')
                config = locked['config']
                real = (config['mode'] == 'development' and config['provider']['kind'] == 'responses'
                        and config['provider']['model'] == expected_model
                        and config['provider'].get('accepted_returned_models') == [expected_model]
                        and not evaluation['synthetic'] and evaluation['schema'] == 'avb.evaluation.v1'
                        and evaluation['result_kind'] in {'official_benchmark', 'research_protocol'})
                members = combined_members(Path(args['campaign']), locked, sealed, args['experts'])
                by_input, member_roots = defaultdict(list), {}
                for member, member_root in members:
                    by_input[member['definition']['sample_sha256']].append(member)
                    member_roots[member['job']] = member_root
                for ref in locked['samples']:
                    sample = Sample(ref['path'])
                    if sample.sha256 != ref['sha256']:
                        raise Invalid('Qualified input identity changed')
                    if sample.manifest['task_id'] not in requirements:
                        continue
                    rows = by_input[sample.sha256]
                    arms = {arm: [m for m in rows if m['definition']['arm'] == arm] for arm in ('native', 'one_pass', 'E1')}
                    complete = all(values and all(m['state'] == 'completed' for m in values) for values in arms.values())
                    billed = all(m['usage'].get('agent_calls', 0) > 0 and m['usage'].get('usd_micros', 0) > 0
                                 for arm in ('native', 'one_pass') for m in arms[arm])
                    # Exact expert reuse carries the original hashed receipt;
                    # zero new forwards must not require duplicate inference.
                    original_receipts = [load_json(member_roots[m['job']] / 'trials' / m['job'] / 'worker-receipt.json')
                                         for m in arms['E1']]
                    physical = all(r.get('synthetic') is False and r.get('state') == 'completed'
                                   and r.get('sample_sha256') == sample.sha256
                                   and r.get('expert_identity_sha256') == m['definition']['expert_identity_sha256']
                                   and type(r.get('gpu_forwards')) is int and r['gpu_forwards'] > 0
                                   for m, r in zip(arms['E1'], original_receipts))
                    observed[sample.manifest['task_id']].append({
                        'campaign': locked['campaign'], 'sample_sha256': sample.sha256,
                        'source_family': sample.manifest['source_family'], 'frames': len(sample.manifest['frames']),
                        'synthetic': sample.manifest['synthetic'], 'all_paired_outputs_complete': complete,
                        'real_model_and_expert_evidence': real and billed and physical and not sample.manifest['synthetic'],
                        'native_cost_usd_micros': sum(m['usage']['usd_micros'] for m in arms['native']),
                        'one_pass_cost_usd_micros': sum(m['usage']['usd_micros'] for m in arms['one_pass']),
                        'quality_used_for_selection': False})
        except (Invalid, NeedsReview, OSError, KeyError) as error:
            blockers.append({'pipeline_index': pipelines.index(path), 'error_type': type(error).__name__,
                             'reason': 'Missing, incomplete, changed or unqualified original pipeline evidence'})
    tasks = {}
    for task, requirement in requirements.items():
        rows = observed[task]
        # Repeat episodes or duplicate pipelines do not create extra videos.
        paired = {r['sample_sha256']: r for r in rows if r['all_paired_outputs_complete']
                  and r['real_model_and_expert_evidence']}
        longest = max((r['frames'] for r in paired.values()), default=0)
        ready = len(paired) >= requirement['minimum_paired_inputs'] and longest >= requirement['minimum_complete_frames']
        tasks[task] = {'requirements': requirement, 'evidence_inputs': len(rows),
                       'real_paired_inputs': len(paired), 'longest_real_paired_input': longest,
                       'real_development_qualified': ready, 'observations': rows}
    qualified = not blockers and all(t['real_development_qualified'] for t in tasks.values())
    return {'schema': 'avb.qualification-report.v1', 'plan_sha256': digest(plan),
            'expected_model': expected_model, 'protocols': tasks, 'pipelines': pipeline_rows, 'blockers': blockers,
            'real_development_qualified': qualified, 'needs_review': not qualified,
            'formal_execution_enabled': False, 'allocation_holds_released': 0,
            'scope': 'Complete paired development evidence only; source/expert review, exact formal membership, total budget and second storage are separate gates',
            'model_requests': 0, 'gpu_operations': 0}


def qualify_to_file(plan, output):
    result = qualify(plan)
    write_json(output, result, immutable=True)
    return result


def combine_qualifications(plan, output):
    """Combine independently verified frozen runtimes without re-running them.

    Each original controller envelope binds its own runtime and qualification
    plan. Counts are recomputed from paired observations; an earlier failure
    remains present and a repeat never increases the number of input videos.
    This is an evidence operation, never a release of formal work or a hold.
    """
    if (set(plan) != {'schema', 'expected_model', 'protocols', 'evidence'}
            or plan['schema'] != 'avb.qualification-combination-plan.v1'
            or not isinstance(plan['expected_model'], str) or not plan['expected_model']):
        raise Invalid('A fixed qualification combination plan is required')
    requirements = plan['protocols']
    if not isinstance(requirements, dict) or not requirements or set(requirements) - set(TASKS):
        raise Invalid('Freeze all required qualification protocols')
    for task, row in requirements.items():
        if set(row) != {'minimum_complete_frames', 'minimum_paired_inputs'}:
            raise Invalid('Qualification requirements cannot be replaced')
        integer(row['minimum_complete_frames'], task + ' complete-frame requirement', 1)
        integer(row['minimum_paired_inputs'], task + ' paired-input requirement', 1)
    evidence = plan['evidence']
    if not isinstance(evidence, list) or not 1 <= len(evidence) <= 27:
        raise Invalid('Name a bounded nonempty set of original qualification receipts')
    observed, seen, sources, blockers = defaultdict(list), set(), [], []
    paths, pipelines = set(), set()
    for index, binding in enumerate(evidence):
        if set(binding) != {'path', 'sha256', 'source_revision', 'plan_sha256'}:
            raise Invalid('Bind each original envelope, runtime and qualification plan')
        path = Path(binding['path'])
        if (not path.is_absolute() or any(p.is_symlink() for p in [path, *path.parents])
                or path in paths or file_hash(path) != binding['sha256']):
            raise Invalid('Original qualification envelope is missing, duplicated or changed')
        paths.add(path)
        envelope = load_artifact_json(path)
        report = envelope.get('qualification', {})
        if (envelope.get('original_source_revision') != binding['source_revision']
                or report.get('schema') != 'avb.qualification-report.v1'
                or report.get('expected_model') != plan['expected_model']
                or report.get('plan_sha256') != binding['plan_sha256']
                or report.get('model_requests') != 0 or report.get('gpu_operations') != 0
                or report.get('formal_execution_enabled') is not False
                or report.get('allocation_holds_released') != 0):
            raise Invalid('Qualification must retain its exact model, runtime and zero-inference scope')
        if report.get('blockers'):
            blockers.append({'evidence_index': index, 'reason': 'original qualification has unresolved evidence'})
        for row in report.get('pipelines', []):
            identity = row['pipeline_sha256']
            if identity in pipelines:
                raise Invalid('One original pipeline cannot be counted twice')
            pipelines.add(identity)
            if row['verified_stages'] != row['planned_stages']:
                blockers.append({'evidence_index': index, 'reason': 'original pipeline is not fully delivered'})
        if not report.get('pipelines'):
            raise Invalid('Original pipeline verification is required')
        for task, task_report in report['protocols'].items():
            if task not in requirements or task_report['requirements'] != requirements[task]:
                raise Invalid('An original qualification used different protocol thresholds')
            for row in task_report['observations']:
                key = row['campaign'], row['sample_sha256']
                if key in seen or row.get('quality_used_for_selection') is not False:
                    raise Invalid('Repeated or quality-selected qualification evidence')
                seen.add(key)
                integer(row['frames'], 'complete qualification frames', 1)
                for field in ('synthetic', 'all_paired_outputs_complete', 'real_model_and_expert_evidence'):
                    if type(row.get(field)) is not bool:
                        raise Invalid('Qualification flags must be explicit booleans')
                for field in ('native_cost_usd_micros', 'one_pass_cost_usd_micros'):
                    integer(row[field], 'original qualification usage')
                observed[task].append(row)
        sources.append(binding)
    tasks = {}
    for task, requirement in requirements.items():
        rows = observed[task]
        paired = {r['sample_sha256']: r for r in rows if r['all_paired_outputs_complete']
                  and r['real_model_and_expert_evidence'] and not r['synthetic']
                  and r['native_cost_usd_micros'] > 0 and r['one_pass_cost_usd_micros'] > 0}
        longest = max((r['frames'] for r in paired.values()), default=0)
        ready = len(paired) >= requirement['minimum_paired_inputs'] and longest >= requirement['minimum_complete_frames']
        tasks[task] = {'requirements': requirement, 'evidence_inputs': len(rows),
            'real_paired_inputs': len(paired), 'longest_real_paired_input': longest,
            'real_development_qualified': ready, 'observations': rows}
    qualified = not blockers and all(row['real_development_qualified'] for row in tasks.values())
    result = {'schema': 'avb.combined-qualification-report.v1', 'plan_sha256': digest(plan),
        'expected_model': plan['expected_model'], 'protocols': tasks, 'evidence': sources,
        'blockers': blockers, 'real_development_qualified': qualified, 'needs_review': not qualified,
        'formal_execution_enabled': False, 'allocation_holds_released': 0,
        'model_requests': 0, 'gpu_operations': 0, 'quality_used_for_selection': False}
    write_json(output, result, immutable=True)
    return result
