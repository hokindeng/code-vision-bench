"""Versioned point inputs, submission binding and GT-free trajectory previews."""
import copy
import io

import numpy as np

from .contracts import ContractError, digest, validate_episode
from .point_contract import descriptor, validate_prediction, validate_queries

VERIFIER = 'first-query-point-evidence-v1'
REQUIRED = ['path', 'sha256', 'frame_ids', 'input_digest', 'point_binding']


def numeric_contract(query):
    q = validate_queries(query)
    return dict(task='point_tracking', shape=[len(query['frame_ids']), len(q), 3],
                format='npy', frame_ids=query['frame_ids'], dtype=['<f4'], max_bytes=2_000_000)


def binding(assets, query):
    return digest(dict(query=query, frames=[{k: a[k] for k in ['name', 'role', 'sha256']} for a in assets]))


def validate_runtime_context(context):
    out = context['output']; q = out.get('point_query')
    validate_queries(q)
    if (context['task'] != 'point_tracking' or set(out) != {'required', 'numeric', 'input_digest', 'point_query'}
            or out['required'] != REQUIRED or out['numeric'] != numeric_contract(q)
            or not 2 <= len(q['frame_ids']) <= 81 or not 1 <= len(q['queries']) <= 64
            or q['source_width'] > 832 or q['source_height'] > 480):
        raise ContractError('Explicit bounded point runtime contract required')
    assets = context['assets']
    if (len(assets) != len(q['frame_ids'])
            or [a['name'] for a in assets] != [f'frames/{i:03d}.png' for i in range(len(assets))]
            or any(a['role'] not in {'rgb', 'video_frame'} for a in assets)
            or out['input_digest'] != binding(assets, q)):
        raise ContractError('Only ordered bound RGB and public point queries are permitted')
    return q


def runtime_episode(assets, query):
    identity = binding(assets, query)
    e = dict(id='point-'+identity[:24], task='point_tracking', seed=0, assets=copy.deepcopy(assets),
        instruction='Track each supplied point identity from its query frame through the RGB video. '
        'Return float32[T,N,3] in the supplied query order, [x,y,binary_visible] on continuous 256 scale. '
        'Before a query keep its initial x/y and visible=0; at its query use the exact x/y and visible=1. '
        'Visible coordinates must be in [0,256); invisible coordinates may lie in [-256,512]. '
        'No clipping of future points. Include point_binding with schema, query_digest, frame_ids and '
        'query_ids from output.point_query. Verification checks format and initialization, not accuracy '
        'or semantic identity. Inspect your own preview and use a later reply to submit when configured.',
        output=dict(required=REQUIRED, numeric=numeric_contract(query), input_digest=identity,
                    point_query=copy.deepcopy(query)))
    validate_episode(e); validate_runtime_context(e)
    return e


def verify(prediction, prediction_descriptor, contract):
    q = contract['point_query']
    validate_prediction(prediction, prediction_descriptor.get('point_binding'), q)
    return dict(version=VERIFIER, numeric_valid=True, initialization_preserved=True,
        frames=len(q['frame_ids']), queries=len(q['queries']), GT_used=False,
        semantic_identity_verified=False, quality_score=None,
        visible_point_frames=int(prediction[..., 2].sum()), evaluation_excludes_query_and_prior_frames=True)


def preview(rgb, prediction, query):
    from PIL import Image, ImageDraw, ImageFont
    validate_prediction(prediction, descriptor(query), query)
    if len(rgb) != len(query['frame_ids']) or any(
            a.shape != (query['source_height'], query['source_width'], 3) for a in rgb):
        raise ContractError('Point preview source geometry differs')
    positions = sorted(set(np.linspace(0, len(rgb)-1, min(4,len(rgb))).round().astype(int).tolist()))
    colors = ['#E69F00','#56B4E9','#009E73','#F0E442','#0072B2','#D55E00','#CC79A7','#FFFFFF']
    width = 384; height = round(width*query['source_height']/query['source_width'])
    canvas = Image.new('RGB', (width*2, (height+30)*2+62), '#14232D'); draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14)
    for cell,t in enumerate(positions):
        left=(cell%2)*width; top=(cell//2)*(height+30)
        canvas.paste(Image.fromarray(rgb[t]).resize((width,height)),(left,top+30))
        draw.text((left+8,top+7),f'Frame {query["frame_ids"][t]} | predicted tracks',fill='white',font=font)
        for j,q in enumerate(query['queries']):
            if not prediction[t,j,2]:continue
            x=left+float(prediction[t,j,0])*width/256; y=top+30+float(prediction[t,j,1])*height/256
            color=colors[j%len(colors)]
            draw.ellipse((x-4,y-4,x+4,y+4),fill=color,outline='black',width=1)
            draw.text((x+5,y-8),str(j),fill=color,stroke_width=1,stroke_fill='black',font=font)
    draw.text((8,canvas.height-52),'Colors / numbers follow the supplied query order; invisible points are omitted.',fill='white',font=font)
    draw.text((8,canvas.height-28),'Input + own prediction only. Identity and accuracy are not certified.',fill='#B3C5CF',font=font)
    stream=io.BytesIO();canvas.save(stream,format='PNG')
    if len(stream.getvalue())>2_000_000:raise ContractError('Point preview exceeds image allowance')
    return stream.getvalue(),dict(positions=positions,query_ids=[q['query_id'] for q in query['queries']],
        task='point_tracking',GT_used=False,semantic_identity_verified=False,width=canvas.width,height=canvas.height)
