"""Input-only contract for the first frozen video-model mask interface.

These constants define one small interface, not general video-model support.
No model, credential, evaluator, label, or quality score is loaded here.
"""
from __future__ import annotations

import math
import re

from .contracts import ContractError, digest
from .prefix_inputs import validate_episode

MODEL_COMMIT = '1bd15db51f69e215bd903d4873ffe41cc9b9bf03'
MODEL_REVISION = 'ad7ecffded453e2d09ede20fa0dc013bcf39ffd4'
GEOMETRY_SHA = '2ae3b164f5c341d22387e1028cd9589b7f721be42139763441181145e7c3bbea'
SCOPE = 'omni-mask-common25-v1'
PROMPT = ('Segment only {target} in every frame. Make every pixel belonging to {target} white '
          'and all other pixels black. Preserve geometry and frame order and output the mask video.')
PARAMETERS = dict(frames=25, height=256, width=448, max_pixels=113595,
                  fps=24.0, steps=50, guidance=1.5, seed=42, optimization='reuse',
                  dtype='bfloat16', cpu_offload=True, decoding='binary-rgb-v1',
                  restoration='Omni2.Grid.restore-bilinear-before-threshold',
                  time_basis='source_frame_indices; 24fps is model conditioning, not measured source PTS')


def target_prompt(target):
    if (not isinstance(target, str) or not target.strip() or '\x00' in target
            or len(target.encode()) > 512):
        raise ContractError('Bounded nonempty target description required')
    return PROMPT.format(target=target)


def validate_deployment(deployment):
    required = {'source', 'assets', 'python', 'geometry', 'manifest', 'manifest_sha256'}
    if not isinstance(deployment, dict) or set(deployment) != required:
        raise ContractError('Explicit video-model deployment manifest required')
    for name in required - {'manifest_sha256'}:
        path = deployment[name]
        if (not isinstance(path, str) or not path.startswith('/data/code-vision/')
                or '..' in path.split('/') or not re.fullmatch(r'[A-Za-z0-9_./-]+', path)):
            raise ContractError('Deployment assets must remain in the project tree')
    if not re.fullmatch('[a-f0-9]{64}', deployment['manifest_sha256']):
        raise ContractError('Frozen deployment manifest hash required')


def validate_job(job):
    if (not isinstance(job, dict) or set(job) != {'scope', 'episode', 'target', 'parameters',
            'deployment', 'model_forwards_max', 'execution_enabled'} or job['scope'] != SCOPE
            or type(job['execution_enabled']) is not bool or job['model_forwards_max'] != 1
            or job['parameters'] != PARAMETERS):
        raise ContractError('Frozen one-forward mask job required')
    e = job['episode']
    if validate_episode(e) != 25 or e['task'] != 'referring_seg':
        raise ContractError('Only the 25-frame referring mask interface is accepted')
    target_prompt(job['target']); validate_deployment(job['deployment'])
    return 25


def validate_diagnostics(value, n, successful):
    fields = {'encoding', 'format_valid', 'chromatic_fraction', 'ambiguous_fraction',
              'foreground_pixels_per_frame', 'all_empty', 'all_full'}
    if value is None:
        if successful: raise ContractError('Successful video masks need input-only diagnostics')
        return
    if (not isinstance(value, dict) or set(value) != fields or value['encoding'] != 'binary-rgb-v1'
            or type(value['format_valid']) is not bool or successful and not value['format_valid']):
        raise ContractError('Unexpected video-mask diagnostics')
    for key in ['chromatic_fraction', 'ambiguous_fraction']:
        x=value[key]
        if type(x) not in {int,float} or not math.isfinite(x) or not 0 <= x <= 1:
            raise ContractError('Bounded format fractions required')
    counts=value['foreground_pixels_per_frame']
    if value['format_valid']:
        if (not isinstance(counts,list) or len(counts)!=n
                or any(type(x) is not int or not 0<=x<=480*832 for x in counts)
                or type(value['all_empty']) is not bool or type(value['all_full']) is not bool
                or value['all_empty']!=all(x==0 for x in counts)
                or value['all_full']!=all(x==480*832 for x in counts)):
            raise ContractError('Foreground diagnostics disagree with numeric contract')
    elif counts is not None or value['all_empty'] is not None or value['all_full'] is not None:
        raise ContractError('Invalid rendering cannot claim numeric mask statistics')


def deployment_identity(manifest):
    """Stable model/environment identity; actual files are checked by the worker."""
    if (not isinstance(manifest,dict) or set(manifest) != {'source_commit','model_revision',
            'source_files','packages','python','geometry_sha256','assets_manifest_sha256'}
            or manifest['source_commit']!=MODEL_COMMIT or manifest['model_revision']!=MODEL_REVISION
            or manifest['geometry_sha256']!=GEOMETRY_SHA or not manifest['source_files']
            or not manifest['packages']):
        raise ContractError('Pinned published Omni and external geometry identity required')
    for name,checksum in manifest['source_files'].items():
        if (not isinstance(name,str) or not name.startswith('model/omni_reason/')
                or '..' in name.split('/') or not re.fullmatch('[a-f0-9]{64}',checksum)):
            raise ContractError('Unexpected model source identity')
    return digest(manifest)
