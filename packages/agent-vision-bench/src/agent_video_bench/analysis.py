"""Post-seal, scorer-owned inference for a preregistered complete formal suite.

This module has no Agent, provider, scheduler, or cloud dependency. It uses the
official sufficient statistics already produced by the independent scorer.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time

from .common import Invalid, atomic_write, digest, file_hash, finite, inside, integer, load_artifact_json, load_json, tree_manifest, write_json
from .evaluation import combined_members, validate_scores, verified_seal
from .protocol_metrics import ProtocolMetrics
from .protocol_settings import validate_settings
from .references import verify_references
from .statistics import holm, paired_cluster_interval, paired_cluster_randomization
from .tasks import TASKS


def validate_contract(contract):
    fields = {'schema', 'protocol_inputs', 'left_arm', 'right_arm', 'repeat', 'cohorts',
              'primary_cohort', 'bootstrap_seed', 'randomization_seed', 'draws', 'alpha',
              'multiple_testing', 'missing_p_value', 'noninferiority_claims'}
    if (set(contract) != fields or contract['schema'] != 'avb.statistics-contract.v1'
            or contract['left_arm'] != 'native' or contract['right_arm'] != 'E1'
            or contract['repeat'] != 0 or type(contract['repeat']) is not int
            or contract['cohorts'] != ['all', 'official-audit', 'sealed-confirmation']
            or contract['primary_cohort'] != 'all' or contract['multiple_testing'] != 'holm'
            or contract['missing_p_value'] != 1 or contract['noninferiority_claims'] is not False):
        raise Invalid('An explicit primary native/E1 statistical contract is required')
    if not isinstance(contract['protocol_inputs'], dict) or not contract['protocol_inputs'] or set(contract['protocol_inputs']) - set(TASKS):
        raise Invalid('Freeze the complete protocol family and input counts')
    for task, count in contract['protocol_inputs'].items():
        integer(count, task + ' primary inputs', 1)
    integer(contract['bootstrap_seed'], 'bootstrap seed')
    integer(contract['randomization_seed'], 'randomization seed')
    integer(contract['draws'], 'statistical draws', 100, 100000)
    if finite(contract['alpha'], 'alpha') != 0.05:
        raise Invalid('The preregistered family-wise alpha is 0.05')
    return contract


def protocol_summary(task, records, expected_samples, scorer, contract, *, deadline):
    """Retain failures, pair exact inputs, and recompute nonlinear aggregates."""
    validate_contract(contract)
    if task not in contract['protocol_inputs'] or len(expected_samples) != contract['protocol_inputs'][task]:
        raise Invalid('Primary analysis input count changed')
    if len(expected_samples) != len(set(expected_samples)):
        raise Invalid('Duplicate primary analysis input')
    selected = [r for r in records if r['task_id'] == task and r['repeat'] == 0
                and r['arm'] in {'native', 'E1'}]
    indexed = {}
    for row in selected:
        key = row['sample_sha256'], row['arm']
        if (key in indexed or row['sample_sha256'] not in expected_samples
                or row['metric'] != TASKS[task].metric
                or row['split'] not in {'official-audit', 'sealed-confirmation'}
                or type(row['fallback']) is not bool):
            raise Invalid('Primary analysis member, metric, cohort or failure flag changed')
        indexed[key] = row
    if set(indexed) != {(sha, arm) for sha in expected_samples for arm in ('native', 'E1')}:
        raise Invalid('Primary analysis must retain every planned Agent/expert pair')
    pairs = []
    for sha in sorted(expected_samples):
        left, right = indexed[sha, 'native'], indexed[sha, 'E1']
        if (left['source_family'], left['split']) != (right['source_family'], right['split']):
            raise Invalid('Paired source family or cohort differs')
        pairs.append({'id': sha, 'source_family': left['source_family'], 'split': left['split'],
                      'left': left, 'right': right})
    # Source labels are shared across arms and renderings, never counted as
    # independent frames, points, queries, or repeated Agent episodes.
    if any(len({p['split'] for p in pairs if p['source_family'] == family}) > 1
           for family in {p['source_family'] for p in pairs}):
        raise Invalid('A statistical source family straddles exposure cohorts')
    direction = 1 if TASKS[task].higher_is_better else -1
    def aggregate(rows, weights):
        if time.time() >= deadline:
            raise TimeoutError('Finite statistical analysis window elapsed')
        return direction * scorer.aggregate(task, rows, weights)['value']
    output = []
    for cohort in contract['cohorts']:
        rows = [p for p in pairs if cohort == 'all' or p['split'] == cohort]
        if not rows:
            output.append({'task_id': task, 'cohort': cohort, 'paired_inputs': 0,
                           'source_families': 0, 'inference_available': False,
                           'reason': 'empty preregistered cohort', 'p_value': None})
            continue
        left = scorer.aggregate(task, [p['left'] for p in rows])['value']
        right = scorer.aggregate(task, [p['right'] for p in rows])['value']
        families = len({p['source_family'] for p in rows})
        result = {'task_id': task, 'cohort': cohort, 'metric': TASKS[task].metric,
            'higher_is_better': TASKS[task].higher_is_better, 'left_arm': 'native', 'right_arm': 'E1',
            'left_value': left, 'right_value': right, 'agent_advantage': direction * (left-right),
            'paired_inputs': len(rows), 'source_families': families,
            'agent_fallbacks': sum(p['left']['fallback'] for p in rows),
            'expert_fallbacks': sum(p['right']['fallback'] for p in rows),
            'inference_available': families >= 2, 'confirmation_evidence': cohort == 'sealed-confirmation'}
        if families >= 2:
            bootstrap = paired_cluster_interval(rows, aggregate, seed=contract['bootstrap_seed'], draws=contract['draws'])
            randomized = paired_cluster_randomization(rows, aggregate, seed=contract['randomization_seed'], draws=contract['draws'])
            result.update(ci95_agent_advantage=bootstrap['ci95'], p_value=randomized['p_value'],
                          bootstrap=bootstrap, randomization=randomized)
        else:
            result.update(ci95_agent_advantage=None, p_value=None,
                          reason='fewer than two independent source families; descriptive results only')
        output.append(result)
    return output


def adjust_protocol_family(rows, contract):
    """Unavailable tests retain their preregistered place in each Holm family."""
    expected = set(contract['protocol_inputs'])
    for cohort in contract['cohorts']:
        subset = [r for r in rows if r['cohort'] == cohort]
        if len(subset) != len(expected) or {r['task_id'] for r in subset} != expected:
            raise Invalid('Multiplicity family lost or duplicated a protocol')
        adjusted = holm({r['task_id']:r['p_value'] if r['p_value'] is not None else 1 for r in subset})
        for row in subset:
            row['holm_p_value'] = adjusted[row['task_id']] if row['p_value'] is not None else None
            row['holm_family_size'] = len(expected)
            row['primary_family'] = cohort == contract['primary_cohort']
            row['supports_agent_superiority_in_this_cohort'] = bool(
                row['inference_available'] and not row.get('expert_fallbacks', 0)
                and row.get('agent_advantage', 0) > 0
                and row['ci95_agent_advantage'][0] > 0
                and row['holm_p_value'] <= contract['alpha'])
    return rows


def verify_evaluation_receipt(pipeline_root, stage):
    """Use the pipeline's receipt contract, including its nested file manifest."""
    if stage['kind'] != 'evaluate':
        raise Invalid('Statistical evidence must be an independent evaluation stage')
    receipt = load_artifact_json(Path(pipeline_root) / 'stages' / stage['id'] / 'receipt.json')
    evidence = {'files': tree_manifest(stage['arguments']['output'])}
    if receipt['stage_sha256'] != digest(stage) or receipt['evidence'] != evidence:
        raise Invalid('Original independent scoring evidence changed')
    return receipt


def analyze(plan, output):
    if (set(plan) != {'schema', 'suite', 'suite_sha256', 'contract', 'maximum_wall_seconds'}
            or plan['schema'] != 'avb.statistics-plan.v1'):
        raise Invalid('An explicit frozen statistical execution plan is required')
    contract = validate_contract(plan['contract'])
    integer(plan['maximum_wall_seconds'], 'analysis wall seconds', 1, 86400)
    deadline = time.time() + plan['maximum_wall_seconds']
    root, output = Path(plan['suite']).resolve(), Path(output).absolute()
    if output.exists() or root == output or root in output.parents or any(p.is_symlink() for p in [output,*output.parents]):
        raise Invalid('Statistical output must be new and separate from the original suite')
    frozen = load_json(root/'suite.json'); pipeline = load_json(root/'pipeline/pipeline.json')
    results = load_json(root/'results.json')
    if (digest(frozen) != plan['suite_sha256'] or frozen['mode'] != 'formal'
            or results['suite_sha256'] != plan['suite_sha256'] or results['mode'] != 'formal'
            or frozen['pipeline_sha256'] != digest(pipeline)
            or frozen['planned_inputs'] != sum(contract['protocol_inputs'].values())):
        raise Invalid('Statistical input must be the complete nominated formal suite')
    for binding in pipeline['inputs'].values():
        if file_hash(binding['path']) != binding['sha256']:
            raise Invalid('A predeclared statistical pipeline input changed')
    stages = [s for s in pipeline['stages'] if s['kind'] == 'evaluate']
    if {s['unit'] for s in stages} != {r['unit'] for r in results['units']} or len(stages) != len(results['units']):
        raise Invalid('Statistical suite omitted an evaluated unit')
    records, expected, scorers, bindings, costs = [], defaultdict(list), {}, [], defaultdict(int)
    for stage in stages:
        args=stage['arguments']; campaign=Path(args['campaign']); evaluation_root=Path(args['output'])
        locked, sealed=verified_seal(campaign)
        if (locked['config']['mode'] != 'formal'
                or locked['config'].get('statistics_contract_sha256') != digest(contract)):
            raise Invalid('Statistics must be frozen in every formal campaign before execution')
        members=combined_members(campaign,locked,sealed,args['experts'])
        verify_evaluation_receipt(root/'pipeline', stage)
        evaluation=load_json(evaluation_root/'evaluation.json'); request=load_json(evaluation_root/'request.json',max_bytes=128_000_000)
        scores=load_json(evaluation_root/'scores.json'); spec_path=Path(args['scorer_spec']);spec=load_json(spec_path)
        if (evaluation['synthetic'] or evaluation['campaign'] != locked['campaign']
                or scores != evaluation['scores'] or file_hash(evaluation_root/'scores.json') != evaluation['scores_sha256']
                or file_hash(campaign/'prediction-seal.json') != evaluation['prediction_seal_sha256']
                or digest(spec['contract']) != evaluation['contract_sha256']
                or digest(spec['contract']) != locked['config']['evaluation_contract_sha256']
                or request['contract'] != spec['contract']):
            raise Invalid('Statistical scorer or sealed result identity changed')
        validate_scores(scores,request)
        by_job={m['job']:m for m in request['members']}
        if {m['job'] for m,_ in members} != set(by_job):
            raise Invalid('Statistical records do not cover every sealed prediction')
        if any(by_job[m['job']]['definition'] != m['definition']
               or by_job[m['job']]['fallback'] != (m['state'] != 'completed') for m,_ in members):
            raise Invalid('A scored identity or failure differs from its original seal')
        for row in scores['records']:
            definition=by_job[row['job']]['definition']
            if (any(row.get(k) != v for k,v in definition.items())
                    or row['fallback'] != by_job[row['job']]['fallback']):
                raise Invalid('Statistical record changed a sealed member or failure')
        for name,sha in spec['contract']['source_files'].items():
            if file_hash(inside(spec_path.parent,name)) != sha:
                raise Invalid('Original scorer bundle changed')
        if file_hash(Path(__file__).with_name('protocol_metrics.py')) != spec['contract']['source_files']['code/agent_video_bench/protocol_metrics.py']:
            raise Invalid('Use the original frozen statistical aggregation implementation')
        settings=validate_settings(spec['contract']['protocol_settings']);verify_references(spec_path.parent/'references',settings)
        scorer=ProtocolMetrics(spec_path.parent/'references',settings)
        for task in settings:
            fingerprint=digest({'settings':settings[task],'references':spec['contract']['references'],
                                'failure_policies':spec['contract']['failure_policies']})
            if task in scorers and scorers[task][0] != fingerprint:
                raise Invalid('Split units changed the protocol aggregation or failure policy')
            scorers[task]=(fingerprint,scorer)
        definitions={t['sample_sha256']:t for t in locked['trials'] if t['arm']=='native' and t['repeat']==0}
        if set(definitions) != {s['sha256'] for s in locked['samples']}:
            raise Invalid('A formal input has no predeclared primary Agent episode')
        for sha,definition in definitions.items():expected[definition['task_id']].append(sha)
        records.extend(scores['records'])
        for member,_ in members:
            definition=member['definition']
            costs[definition['task_id']+'|'+definition['arm']]+=member.get('usage',{}).get('usd_micros',0)
        bindings.append({'unit':stage['unit'],'campaign':locked['campaign'],
            'evaluation_sha256':file_hash(evaluation_root/'evaluation.json'),
            'contract_sha256':evaluation['contract_sha256'],'complete_outputs':len(scores['records'])})
    if set(expected) != set(contract['protocol_inputs']):
        raise Invalid('Statistical protocol denominator differs from the preregistration')
    rows=[]
    for task in sorted(expected):
        rows.extend(protocol_summary(task,records,expected[task],scorers[task][1],contract,deadline=deadline))
    adjust_protocol_family(rows,contract)
    result={'schema':'avb.statistics-results.v1','plan_sha256':digest(plan),'contract_sha256':digest(contract),
        'suite_sha256':plan['suite_sha256'],'bindings':bindings,'comparisons':rows,
        'accounted_api_usd_micros_by_task_arm':dict(costs),
        'noninferiority_claims':False,'cross_protocol_average':None,'automatic_general_vision_claim':False,
        'model_requests':0,'gpu_forwards':0}
    output.mkdir(mode=0o700)
    write_json(output/'plan.json',plan,immutable=True);write_json(output/'results.json',result,immutable=True)
    lines=['# Preregistered paired video benchmark analysis','',
        'Positive advantage favors the Agent. The complete subset includes official-audit sources; only sealed-confirmation is project holdout evidence.',
        'Failures remain in every denominator. Single-source tasks are descriptive; lack of significance does not establish noninferiority.','',
        '| Cohort | Protocol | Inputs / sources | Agent | Expert | Advantage [95% CI] | Holm p | Agent / expert fallbacks |',
        '|---|---|---:|---:|---:|---|---:|---:|']
    for row in rows:
        if not row['paired_inputs']:
            lines.append(f"| {row['cohort']} | {row['task_id']} | 0 / 0 | — | — | — | — | — |")
            continue
        ci=row['ci95_agent_advantage']; interval=f"[{ci[0]:.6g}, {ci[1]:.6g}]" if ci else '[descriptive]'
        p=f"{row['holm_p_value']:.6g}" if row['holm_p_value'] is not None else '—'
        lines.append(f"| {row['cohort']} | {row['task_id']} | {row['paired_inputs']} / {row['source_families']} | "
            f"{row['left_value']:.6g} | {row['right_value']:.6g} | {row['agent_advantage']:.6g} {interval} | {p} | "
            f"{row['agent_fallbacks']} / {row['expert_fallbacks']} |")
    atomic_write(output/'report.md','\n'.join(lines)+'\n',immutable=True)
    return {'schema':result['schema'],'results_sha256':file_hash(output/'results.json'),
            'report_sha256':file_hash(output/'report.md'),'comparisons':len(rows),'model_requests':0,'gpu_forwards':0}
