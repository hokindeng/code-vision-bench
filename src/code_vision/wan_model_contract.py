"""Pinned Wan mask-tool job; no resource discovery, weights, GT or dispatch."""
import re
from .contracts import ContractError
from .prefix_inputs import validate_episode
from .video_model_contract import target_prompt

SCOPE='wan-mask-common25-v1'
REVISION='db79b90c60bbb45ceec9e41b9d5a4df934538ac4'
PARAMETERS=dict(frames=25,height=256,width=448,steps=50,guidance=5.0,
    flow_shift=3.0,conditioning_scale=1.0,mask='all-white-reactive',seed=42,
    dtype='bfloat16',vae_dtype='float32',cpu_offload=True,negative_prompt='',max_sequence_length=512)


def validate_deployment(value):
    fields={'python','assets','geometry','readout_overlay','text_overlay','verified_assets','verified_assets_sha256'}
    if not isinstance(value,dict) or set(value)!=fields:
        raise ContractError('Explicit verified Wan deployment required')
    for name in fields-{'verified_assets_sha256'}:
        path=value[name]
        if (not isinstance(path,str) or not path.startswith('/data/code-vision/')
                or '..' in path.split('/') or not re.fullmatch('[A-Za-z0-9_./-]+',path)):
            raise ContractError('Wan deployment must stay in the project tree')
    if not re.fullmatch('[a-f0-9]{64}',value['verified_assets_sha256']):
        raise ContractError('Original asset-verification hash required')


def validate_job(job):
    if (not isinstance(job,dict) or set(job)!={'scope','episode','target','parameters','deployment',
            'model_forwards_max','execution_enabled'} or job['scope']!=SCOPE
            or job['parameters']!=PARAMETERS or job['model_forwards_max']!=1
            or type(job['execution_enabled']) is not bool):
        raise ContractError('Frozen one-forward Wan job required')
    if validate_episode(job['episode'])!=25 or job['episode']['task']!='referring_seg':
        raise ContractError('Wan accepts only the 25-frame mask task')
    target_prompt(job['target']);validate_deployment(job['deployment'])
    return 25
