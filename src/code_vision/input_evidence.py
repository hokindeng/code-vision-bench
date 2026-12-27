"""Input evidence and visual witnesses; no GT, learned judge, or accuracy score."""
import io
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .contracts import ContractError
from .input_verifier import PREFIX_SCOPE, frame_limit, tracks, verify as consistency

VERSION = 'input-evidence-v2'
PREFIX_VERSION = 'input-evidence-prefix-v1'


def scope_for(version):
    if version == VERSION:
        return 'development17'
    if version == PREFIX_VERSION:
        return PREFIX_SCOPE
    raise ContractError('Unknown input evidence version')


PARAMETERS = {'subpixel_motion_limit': .5, 'spatial_grid': [4, 4],
              'homography_ransac_pixels': 1., 'minimum_tracks': 12,
              'preview_positions': 'uniform_four_including_endpoints',
              'preview_panel_size': [416, 240], 'preview_label_height': 20}


def motion_evidence(rgb):
    """Describe evidence quality; image motion is not assumed to be camera motion."""
    pairs = []
    h, w = rgb[0].shape[:2]
    for i in range(len(rgb)-1):
        p, q, counts = tracks(rgb[i], rgb[i+1])
        row = {'frames': [i,i+1], **counts, 'status': 'insufficient_tracks'}
        if len(p) >= PARAMETERS['minimum_tracks']:
            motion = np.linalg.norm(q-p, axis=1)
            small = motion <= PARAMETERS['subpixel_motion_limit']
            cells = np.clip(np.floor(p/[w/4,h/4]).astype(int), 0, 3)
            cv2.setRNGSeed(0)
            matrix, inliers = cv2.findHomography(p, q, cv2.RANSAC,
                PARAMETERS['homography_ransac_pixels'], maxIters=1000, confidence=.995)
            row.update(status='available', median_flow_pixels=float(np.median(motion)),
                p90_flow_pixels=float(np.quantile(motion,.9)),
                subpixel_track_fraction=float(small.mean()),
                supported_grid_cells=len(set(map(tuple,cells))),
                subpixel_grid_cells=len(set(map(tuple,cells[small]))),
                homography_inlier_fraction=float(inliers.mean()) if matrix is not None else None)
        pairs.append(row)
    return {'pairs':pairs, 'camera_static_inferred':None,
        'cautions':['Moving objects can dominate RGB correspondences even with a static camera',
                    'Homography support can indicate planar structure, rotation, or dynamic foreground',
                    'No input-only statistic here establishes the true camera motion']}


def verify(rgb, prediction, task, *, frame_scope='development17'):
    started = time.monotonic()
    result = consistency(rgb, prediction, task, frame_scope=frame_scope)
    result['version'] = VERSION if frame_scope=='development17' else PREFIX_VERSION
    result['evidence_parameters'] = PARAMETERS
    result['observability'] = motion_evidence(rgb)
    result['selection_score'] = None
    result['wall_seconds'] = round(time.monotonic()-started,6)
    return result


def preview(rgb, prediction, task, *, frame_scope='development17'):
    """One bounded four-frame sheet. It is evidence to inspect, never a score."""
    if len(rgb) != len(prediction) or not 2 <= len(rgb) <= frame_limit(frame_scope, task):
        raise ContractError('Preview requires the verified bounded video')
    positions = sorted(set(int(i) for i in np.linspace(0,len(rgb)-1,min(4,len(rgb))).round()))
    width, height = PARAMETERS['preview_panel_size']
    label = PARAMETERS['preview_label_height']
    canvas = Image.new('RGB',(2*width,len(positions)*(height+label)), 'white')
    draw = ImageDraw.Draw(canvas)
    if task == 'depth':
        # Use one range across all displayed frames; do not hide scale drift.
        low, high = np.percentile(np.log(prediction[positions]),[2,98])
    for row,i in enumerate(positions):
        top = row*(height+label)
        canvas.paste(Image.fromarray(rgb[i]).resize((width,height)), (0,top+label))
        if task == 'referring_seg':
            rgb_float=rgb[i].astype(np.float32)
            color=np.array([255.,40.,40.])
            mask=prediction[i].astype(bool)
            rgb_float[mask]=.55*rgb_float[mask]+.45*color
            panel=Image.fromarray(np.clip(rgb_float,0,255).astype(np.uint8)).resize((width,height))
            description='RGB | prediction mask overlay (red)'
        elif task == 'depth':
            normalized=np.clip((np.log(prediction[i])-low)/max(float(high-low),1e-8),0,1)
            colored=cv2.applyColorMap((normalized*255).astype(np.uint8),cv2.COLORMAP_VIRIDIS)
            panel=Image.fromarray(cv2.cvtColor(colored,cv2.COLOR_BGR2RGB)).resize((width,height))
            description='RGB | predicted log depth (common p2-p98 range)'
        elif task == 'camera_pose':
            panel=Image.new('RGB',(width,height),'white');pdraw=ImageDraw.Draw(panel)
            centers=prediction[:,:3,3]
            bound=max(float(np.max(np.abs(centers))),1e-8)
            for offset,axes,title in [(0,(0,1),'XY'),(width//2,(0,2),'XZ')]:
                points=[(offset+width/4+float(v[axes[0]])/bound*80,
                         height/2-float(v[axes[1]])/bound*80) for v in centers]
                pdraw.line(points,fill=(120,120,120),width=2)
                x,y=points[i];pdraw.ellipse((x-4,y-4,x+4,y+4),fill='red')
                pdraw.text((offset+8,5),title+' predicted centers',fill='black')
            r=prediction[i,:3,:3]@prediction[0,:3,:3].T
            angle=float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
            pdraw.text((8,height-28),'Rotation from frame 0: %.3f deg'%angle,fill='black')
            description='RGB | predicted trajectory (arbitrary scale)'
        else:
            raise ContractError('Unsupported preview task')
        canvas.paste(panel,(width,top+label))
        draw.text((4,top+3),'Position %d: %s'%(i,description),fill='black')
    stream=io.BytesIO();canvas.save(stream,format='PNG')
    payload=stream.getvalue()
    if len(payload)>2_000_000:
        raise ContractError('Preview exceeds image allowance')
    return payload, {'positions':positions,'width':canvas.width,'height':canvas.height,
        'task':task,'semantic_identity_verified':False,'GT_used':False}
