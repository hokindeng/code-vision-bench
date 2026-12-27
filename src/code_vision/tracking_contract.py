"""Single-object first-frame query contract for the next common interface.

Input-only validation, no dataset/GT loading or semantic quality estimate. This
module alone does not register a task in the runner or certify a model adapter.
"""
from __future__ import annotations

import numpy as np
from .contracts import ContractError
from .numeric import validate_array


VERSION='first-frame-box-query-v1'
VERIFIER='first-frame-tracking-evidence-v1'
COORDINATES='xyxy continuous image edges; x=256*x_source/width, y=256*y_source/height'


def validate_query(query,frame_ids):
    if (not isinstance(frame_ids,list) or not 2<=len(frame_ids)<=81
            or any(type(x) is not int or x<0 for x in frame_ids)
            or any(b<=a for a,b in zip(frame_ids,frame_ids[1:]))):
        raise ContractError('Explicit increasing source frame IDs required')
    if (not isinstance(query,dict) or set(query)!={'version','frame_id','box_xyxy','source_height','source_width','coordinates'}
            or query['version']!=VERSION or type(query['frame_id']) is not int or query['frame_id']!=frame_ids[0]
            or query['coordinates']!=COORDINATES
            or type(query['source_height']) is not int or not 1<=query['source_height']<=480
            or type(query['source_width']) is not int or not 1<=query['source_width']<=832
            or not isinstance(query['box_xyxy'],list) or len(query['box_xyxy'])!=4
            or any(type(x) not in {int,float} for x in query['box_xyxy'])):
        raise ContractError('Only a legal first-frame box and explicit source grid are permitted')
    box=np.asarray(query['box_xyxy'],dtype=np.float64)
    validate_array(np.r_[box,1.0].reshape(1,1,5),'object_tracking',(1,1,5))
    return box


def output_contract(frame_ids):
    if (not isinstance(frame_ids,list) or not 2<=len(frame_ids)<=81
            or any(type(x) is not int or x<0 for x in frame_ids)
            or any(b<=a for a,b in zip(frame_ids,frame_ids[1:]))):
        raise ContractError('Explicit increasing source frame IDs required')
    return dict(task='object_tracking',shape=[len(frame_ids),1,5],format='npy',
                frame_ids=frame_ids,dtype=['<f4','<f8'],max_bytes=16000)


def verify(prediction,query,frame_ids,*,prediction_frame_ids):
    box=validate_query(query,frame_ids);contract=output_contract(frame_ids)
    if prediction_frame_ids!=frame_ids:raise ContractError('Track frame mapping changed')
    p=validate_array(prediction,'object_tracking',contract['shape'])
    if p[0,0,4]!=1 or not np.allclose(p[0,0,:4],box,atol=1e-5,rtol=0):
        raise ContractError('Prediction must preserve the supplied initialization')
    area=(p[:,0,2]-p[:,0,0])*(p[:,0,3]-p[:,0,1])
    return dict(version=VERSION,numeric_valid=True,initialization_preserved=True,
        visible_frames=int(p[:,0,4].sum()),empty_invisible_frames=int(((area==0)&(p[:,0,4]==0)).sum()),
        frames=len(p),evaluation_excludes_query_frame=True,GT_used=False,
        semantic_identity_verified=False,quality_score=None)


def runtime_episode(source,query):
    """Reuse only RGB assets plus one public first-frame query; no future labels."""
    import copy
    from .contracts import digest,validate_episode
    validate_episode(source)
    ids=source['output']['numeric']['frame_ids'];validate_query(query,ids)
    assets=copy.deepcopy([a for a in source['assets'] if a['role'] in {'rgb','video_frame'}])
    if sorted(a['name'] for a in assets)!=[f'frames/{i:03d}.png' for i in range(len(ids))]:
        raise ContractError('Tracking requires all explicitly ordered RGB frames')
    binding=digest(dict(frame_ids=ids,query=query,frames=[{k:a[k] for k in ['name','sha256','role']} for a in assets]))
    result=dict(id='tracking-'+binding[:24],task='object_tracking',seed=source.get('seed',0),assets=assets,
        instruction='Track the single object initialized by output.query in the first frame. '
            'Return float32[T,1,5] rows [x1,y1,x2,y2,visible], continuous image-edge coordinates 0..256. '
            'Preserve the supplied first box and visible=1. Later visibility is binary; invisible rows may be all zero. '
            'Do not infer identity from a different task description. Submit the NPY JSON descriptor; '
            'verify, receive its feedback in a subsequent reply, then submit. The first query frame is not scored.',
        output=dict(required=['path','sha256','frame_ids','input_digest'],numeric=output_contract(ids),
            input_digest=binding,query=copy.deepcopy(query)))
    validate_episode(result)
    return result


def validate_runtime_context(context):
    if context['task']!='object_tracking':raise ContractError('Tracking verifier requires object_tracking')
    out=context['output'];ids=out['numeric']['frame_ids']
    if (set(out)!={'required','numeric','input_digest','query'}
            or out['numeric']!=output_contract(ids)
            or out['required']!=['path','sha256','frame_ids','input_digest']):
        raise ContractError('Explicit tracking query/output binding required')
    validate_query(out['query'],ids)
    from .contracts import digest
    assets=context['assets']
    if (len(assets)!=len(ids) or sorted(a['name'] for a in assets)!=[f'frames/{i:03d}.png' for i in range(len(ids))]
            or any(a['role'] not in {'rgb','video_frame'} for a in assets)
            or out['input_digest']!=digest(dict(frame_ids=ids,query=out['query'],
                frames=[{k:a[k] for k in ['name','sha256','role']} for a in assets]))):
        raise ContractError('Tracking permits only bound RGB and the initial query')


def preview(rgb,prediction,query):
    import io
    from PIL import Image,ImageDraw
    if any(a.shape!=(query['source_height'],query['source_width'],3) for a in rgb):
        raise ContractError('Query and source image grids differ')
    positions=sorted(set(np.linspace(0,len(rgb)-1,min(4,len(rgb))).round().astype(int).tolist()))
    canvas=Image.new('RGB',(416,len(positions)*260),'white');draw=ImageDraw.Draw(canvas)
    for row,i in enumerate(positions):
        top=row*260;canvas.paste(Image.fromarray(rgb[i]).resize((416,240)),(0,top+20))
        box=prediction[i,0]
        if box[4]:draw.rectangle((float(box[0])*416/256,top+20+float(box[1])*240/256,
                                 float(box[2])*416/256,top+20+float(box[3])*240/256),outline='red',width=2)
        draw.text((3,top+3),f'Position {i}: predicted box; visible={int(box[4])}',fill='black')
    stream=io.BytesIO();canvas.save(stream,format='PNG')
    if len(stream.getvalue())>2_000_000:raise ContractError('Tracking preview exceeds image budget')
    return stream.getvalue(),dict(positions=positions,task='object_tracking',GT_used=False,
        semantic_identity_verified=False,width=canvas.width,height=canvas.height)
