"""Input-only adapter for first-box tracking through frozen mask video models.

The model sees the original clip with a deterministic green first-frame box.
Numeric boxes do not certify semantic identity. No labels, scorer or dispatch.
"""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .contracts import ContractError, atomic_write, canonical, digest, read_bytes
from .prefix_inputs import numeric_contract, preview_positions, validate_episode
from .tracking_contract import validate_runtime_context, verify

VERSION = 'first-box-video-models-v1'
READOUT = 'query-seeded-mask-union-box-v1'
MODELS = {'omni', 'wan'}
CONDITION = dict(frame_position=0, color=[0, 255, 0], width=4,
                 coordinates='floor-left-top-ceil-right-bottom-minus-one; clipped source pixels')


def target(hint=''):
    if not isinstance(hint, str) or len(hint.encode()) > 256 or '\x00' in hint:
        raise ContractError('Optional target hint is bounded to 256 UTF-8 bytes')
    text = ('the single object enclosed by the green rectangle in the FIRST input frame; '
            'track that same object through later frames, excluding the rectangle itself')
    if hint.strip(): text += '; supplementary appearance hint: ' + hint.strip()
    return text


def validate_job(job):
    fields = {'version', 'model', 'context', 'episode', 'deployment', 'execution_enabled', 'hint', 'readout', 'condition'}
    if (not isinstance(job, dict) or set(job) != fields or job['version'] != VERSION
            or job['model'] not in MODELS or type(job['execution_enabled']) is not bool
            or job['readout'] != READOUT or job['condition'] != CONDITION):
        raise ContractError('Frozen tracking video-model job required')
    c = job['context']
    if not isinstance(c,dict) or set(c)!={'id','task','instruction','assets','output','seed'}:
        raise ContractError('Only protocol input fields may enter the model job')
    validate_runtime_context(c)
    if (any(set(a) != {'name','role','sha256'} for a in c['assets'])
            or [a['name'] for a in c['assets']] != [f'frames/{i:03d}.png' for i in range(25)]
            or c['output']['numeric']['frame_ids'] != list(range(25))
            or c['output']['query']['source_width'] != 832 or c['output']['query']['source_height'] != 480):
        raise ContractError('Only the original 25-frame RGB/query context is allowed')
    e = job['episode']
    if (set(e) != {'id','input_digest','frames'} or e['id'] != c['id']
            or e['input_digest'] != c['output']['input_digest']
            or e['frames'] != [dict(path=a['name'],sha256=a['sha256'],frame_id=i) for i,a in enumerate(c['assets'])]):
        raise ContractError('Tracking transport and context differ')
    from .video_model_contract import validate_deployment as omni
    from .wan_model_contract import validate_deployment as wan
    (omni if job['model'] == 'omni' else wan)(job['deployment']); target(job['hint'])
    return 25


def draw_query(rgb, query):
    if not isinstance(rgb,np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (480,832,3):
        raise ContractError('Original RGB source grid required')
    b=np.asarray(query['box_xyxy'],dtype=float)*np.array([832,480,832,480])/256
    edges=[int(np.floor(b[0])),int(np.floor(b[1])),int(np.ceil(b[2]))-1,int(np.ceil(b[3]))-1]
    edges=[max(0,min(v,831 if i%2==0 else 479)) for i,v in enumerate(edges)]
    edges[2]=max(edges[0],edges[2]);edges[3]=max(edges[1],edges[3])
    image=Image.fromarray(rgb.copy());ImageDraw.Draw(image).rectangle(edges,outline=(0,255,0),width=4)
    return np.asarray(image).copy(), edges


def stage(root, job):
    """Create a bound internal mask episode; never relabel old predictions."""
    validate_job(job);root=Path(root);inner=root/'mask-worker';inner.mkdir(exist_ok=False)
    c=job['context'];frames=[];transforms=[];eid='box-conditioned-'+c['output']['input_digest'][:24]
    for i,a in enumerate(c['assets']):
        raw=read_bytes(root,a['name'],2_000_000)
        if hashlib.sha256(raw).hexdigest()!=a['sha256']:raise ContractError('Original tracking input changed')
        with Image.open(io.BytesIO(raw)) as im:
            if im.mode!='RGB' or im.size!=(832,480):raise ContractError('Unexpected source grid')
            rgb=np.asarray(im).copy()
        edges=None
        if i==0:
            rgb,edges=draw_query(rgb,c['output']['query']);buf=io.BytesIO();Image.fromarray(rgb).save(buf,format='PNG');out=buf.getvalue()
        else:out=raw
        name=f'frames/{i:03d}.png';atomic_write(inner,name,out);h=hashlib.sha256(out).hexdigest()
        transforms.append(dict(position=i,original_sha256=a['sha256'],conditioned_sha256=h,box_pixels=edges))
        frames.append(dict(position=i,frame_id=i,initial_view=i in preview_positions(25),
            path=f'inputs/{eid}/{name}',sha256=h,bytes=len(out)))
    meta=(canonical(dict(version=VERSION,original_input_digest=c['output']['input_digest'],query=c['output']['query'],
        condition=CONDITION,transformations=transforms,GT_used=False))+'\n').encode()
    atomic_write(inner,'metadata.json',meta)
    e=dict(id=eid,task='referring_seg',sequence=eid,scene_family=eid,
        instruction='Segment the referred object in every selected frame: '+target(job['hint']),
        metadata=dict(path=f'inputs/{eid}/metadata.json',bytes=len(meta),sha256=hashlib.sha256(meta).hexdigest()),
        frames=frames,output=numeric_contract('referring_seg',25))
    e['input_digest']=digest(e);validate_episode(e)
    from . import video_model_contract as omni, wan_model_contract as wan
    contract=omni if job['model']=='omni' else wan
    inner_job=dict(scope=contract.SCOPE,episode=e,target=target(job['hint']),parameters=contract.PARAMETERS,
        deployment=job['deployment'],model_forwards_max=1,execution_enabled=job['execution_enabled'])
    contract.validate_job(inner_job);atomic_write(inner,'job.json',(canonical(inner_job)+'\n').encode())
    if job['model']=='wan':atomic_write(inner,'assets.json',read_bytes(root,'assets.json',100000))
    receipt=dict(version=VERSION,original_input_digest=c['output']['input_digest'],
        inner_input_digest=e['input_digest'],inner_job_sha256=digest(inner_job),condition=CONDITION,
        transformations=transforms,GT_used=False)
    atomic_write(root,'conditioning.json',(canonical(receipt)+'\n').encode())
    return inner, receipt


def masks_to_boxes(mask, context):
    validate_runtime_context(context)
    if (not isinstance(mask,np.ndarray) or mask.shape!=(25,480,832) or mask.dtype not in (np.uint8,np.bool_)
            or not np.isin(mask,[0,1]).all()):raise ContractError('Binary source-grid masks required')
    q=context['output']['query'];b=np.asarray(q['box_xyxy'])*np.array([832,480,832,480])/256
    x0,y0=np.floor(b[:2]).astype(int);x1,y1=np.ceil(b[2:]).astype(int)
    seeded=bool(mask[0,y0:y1,x0:x1].any())
    tracks=np.zeros((25,1,5),dtype=np.float32);tracks[0,0]=[*q['box_xyxy'],1]
    if seeded:
        for i in range(1,25):
            ys,xs=np.nonzero(mask[i])
            if len(xs):tracks[i,0]=[xs.min()*256/832,ys.min()*256/480,(xs.max()+1)*256/832,(ys.max()+1)*256/480,1]
    evidence=verify(tracks,q,list(range(25)),prediction_frame_ids=list(range(25)))
    evidence.update(readout=READOUT,first_generated_mask_overlaps_query=seeded,
        no_seed_means_future_invisible=True,component_association='union of generated target foreground; no identity oracle')
    return tracks,evidence
