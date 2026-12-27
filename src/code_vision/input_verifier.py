"""Input/prediction consistency proxies; no labels, evaluator, learned models or selector.

Nominal intrinsics are an explicit heuristic, never supplied from ground truth.
Motion consistency cannot establish semantics or accuracy. Missing evidence is null,
not a perfect score; these diagnostics must be calibrated on development data.
"""
from __future__ import annotations

import hashlib
import io
import time

import cv2
import numpy as np
from PIL import Image

from .contracts import ContractError, read_bytes
from .numeric import validate_array

VERSION='input-consistency-v1'
PREFIX_SCOPE='video-prefix-v1'


def frame_limit(scope, task=None):
    if scope == 'development17':
        return 17
    if scope == PREFIX_SCOPE:
        return 50 if task in {'depth', 'camera_pose'} else 81
    raise ContractError('Unknown explicit verifier frame scope')


PARAMETERS={'maximum_track_width':416,'max_corners':400,'quality_level':.01,
            'min_distance':5,'lk_window':21,'lk_levels':3,'fb_limit_pixels':1.,
            'minimum_tracks':12,'ransac_threshold_pixels':1.,'nominal_focal':'max(width,height)',
            'nominal_principal_point':'image_center','seed':0}


def load_rgb(inputs,assets,*,frame_scope='development17'):
    """Only hashed, explicitly staged RGB frames; ignore all other asset roles."""
    frames=sorted((a for a in assets if a['role'] in {'rgb','video_frame'}),key=lambda a:a['name'])
    if not 2<=len(frames)<=frame_limit(frame_scope): raise ContractError('Verifier frame count exceeds the explicit scope')
    result=[]
    for i,a in enumerate(frames):
        if a['name']!='frames/%03d.png'%i: raise ContractError('Verifier requires explicit ordered frame names')
        data=read_bytes(inputs,a['name'],2_000_000)
        if hashlib.sha256(data).hexdigest()!=a['sha256']: raise ContractError('Verifier input identity changed')
        with Image.open(io.BytesIO(data)) as image:
            if image.mode!='RGB' or image.width>832 or image.height>480: raise ContractError('Verifier RGB bounds')
            result.append(np.asarray(image).copy())
    if len({x.shape for x in result})!=1: raise ContractError('Verifier frame sizes differ')
    return result


def tracks(first,second):
    """Forward/backward checked sparse LK correspondences, in original pixels."""
    h,w=first.shape[:2];scale=min(1.,PARAMETERS['maximum_track_width']/w)
    size=(round(w*scale),round(h*scale))
    a=cv2.resize(cv2.cvtColor(first,cv2.COLOR_RGB2GRAY),size)
    b=cv2.resize(cv2.cvtColor(second,cv2.COLOR_RGB2GRAY),size)
    p=cv2.goodFeaturesToTrack(a,400,.01,5)
    empty=np.empty((0,2),np.float64)
    if p is None: return empty,empty,{'detected':0,'retained':0}
    kw={'winSize':(21,21),'maxLevel':3,'criteria':(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01)}
    q,s,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**kw)
    if q is None: return empty,empty,{'detected':len(p),'retained':0}
    back,t,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**kw)
    if back is None: return empty,empty,{'detected':len(p),'retained':0}
    good=s.ravel().astype(bool)&t.ravel().astype(bool)
    good&=np.linalg.norm((p-back).reshape(-1,2),axis=1)<=1.
    q=q.reshape(-1,2);p=p.reshape(-1,2)
    good&=np.isfinite(q).all(1)&(q[:,0]>=0)&(q[:,0]<size[0]-1)&(q[:,1]>=0)&(q[:,1]<size[1]-1)
    return p[good].astype(np.float64)/scale,q[good].astype(np.float64)/scale,{'detected':len(p),'retained':int(good.sum())}


def nominal_k(h,w):
    return np.array([[max(w,h),0,(w-1)/2],[0,max(w,h),(h-1)/2],[0,0,1]],np.float64)


def rays(points,k):
    return np.column_stack([points,np.ones(len(points))])@np.linalg.inv(k).T


def pose_residual(p,q,first,second,k):
    """Pixel Sampson residual, or rotation reprojection for zero translation.

    Zero motion does not automatically pass or fail: actual image tracks decide.
    """
    relative=np.linalg.inv(second)@first
    r=relative[:3,:3];t=relative[:3,3]
    if np.linalg.norm(t)<1e-8:
        projected=(rays(p,k)@r.T)@k.T
        valid=np.abs(projected[:,2])>1e-9
        residual=np.linalg.norm(projected[valid,:2]/projected[valid,2:]-q[valid],axis=1)
        mode='rotation_reprojection'
    else:
        t=t/np.linalg.norm(t)
        skew=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]])
        fundamental=np.linalg.inv(k).T@skew@r@np.linalg.inv(k)
        x=np.column_stack([p,np.ones(len(p))]);y=np.column_stack([q,np.ones(len(q))])
        fx=x@fundamental.T;fty=y@fundamental
        den=(fx[:,:2]**2).sum(1)+(fty[:,:2]**2).sum(1)
        valid=den>1e-18
        residual=np.abs((y*fx).sum(1)[valid])/np.sqrt(den[valid]);mode='sampson'
    return {'mode':mode,'valid_tracks':len(residual),'median_pixels':float(np.median(residual)) if len(residual) else None}


def sample(array,points):
    return cv2.remap(array.astype(np.float32),points[:,0].astype(np.float32)[:,None],
                     points[:,1].astype(np.float32)[:,None],cv2.INTER_LINEAR).ravel().astype(np.float64)


def depth_residual(p,q,first,second,k):
    """Fit only one positive depth scale to input-derived two-view geometry.

    No GT or camera prediction is used; translation scale comes from triangulation
    of the RGB tracks. Dynamic objects, weak parallax and guessed K remain limits.
    """
    cv2.setRNGSeed(0)
    essential,mask=cv2.findEssentialMat(p,q,k,method=cv2.RANSAC,prob=.999,threshold=1.)
    if essential is None or essential.shape!=(3,3): return {'status':'insufficient_geometry'}
    count,r,t,mask=cv2.recoverPose(essential,p,q,k,mask=mask)
    select=mask.ravel()>0
    if count<12: return {'status':'insufficient_parallax','pose_inliers':int(count)}
    p,q=p[select],q[select]
    xy1=rays(p,k)[:,:2];xy2=rays(q,k)[:,:2]
    xyz=cv2.triangulatePoints(np.eye(3,4),np.column_stack([r,t]),xy1.T,xy2.T)
    valid=np.abs(xyz[3])>1e-9
    xyz=(xyz[:3,valid]/xyz[3:,valid]).T;p,q=p[valid],q[valid]
    transformed=xyz@r.T+t.ravel()
    positive=(xyz[:,2]>0)&(transformed[:,2]>0)&np.isfinite(xyz).all(1)
    xyz=xyz[positive];transformed=transformed[positive];p,q=p[positive],q[positive]
    if len(p)<12: return {'status':'insufficient_positive_geometry'}
    z1=sample(first,p);z2=sample(second,q)
    scale=float(np.median(xyz[:,2]/z1))
    predicted=(rays(p,k)*(z1*scale)[:,None])@r.T+t.ravel()
    valid=predicted[:,2]>1e-9
    projected=predicted[valid]@k.T
    residual=np.linalg.norm(projected[:,:2]/projected[:,2:]-q[valid],axis=1)
    # One common pair scale: per-frame scale drift remains visible.
    log_depth=np.abs(np.log(z2*scale/transformed[:,2]))
    return {'status':'available','pose_inliers':len(p),'valid_projections':int(valid.sum()),
            'median_reprojection_pixels':float(np.median(residual)) if len(residual) else None,
            'median_target_log_depth_residual':float(np.median(log_depth))}


def verify(rgb,prediction,task,*,frame_scope='development17'):
    started=time.monotonic()
    if not 2<=len(rgb)<=frame_limit(frame_scope,task) or any(x.dtype!=np.uint8 or x.ndim!=3 or x.shape[-1]!=3 for x in rgb):
        raise ContractError('Verifier requires bounded RGB video')
    h,w=rgb[0].shape[:2]
    if h>480 or w>832 or any(x.shape!=rgb[0].shape for x in rgb): raise ContractError('Verifier video dimensions')
    shape=[len(rgb),4,4] if task=='camera_pose' else [len(rgb),h,w]
    prediction=validate_array(prediction,task,shape)
    cv2.setNumThreads(1);k=nominal_k(h,w);pairs=[]
    for i in range(len(rgb)-1):
        p,q,counts=tracks(rgb[i],rgb[i+1]);row={'frames':[i,i+1],**counts}
        if len(p)<12: row['status']='insufficient_tracks'
        elif task=='referring_seg':
            a=sample(prediction[i],p)>=.5;b=sample(prediction[i+1],q)>=.5
            foreground=a|b
            row.update(status='available' if foreground.any() else 'no_foreground_track_evidence',
                       foreground_tracks=int(foreground.sum()),
                       foreground_disagreement_fraction=float(np.mean(a[foreground]!=b[foreground])) if foreground.any() else None)
        elif task=='camera_pose':
            row.update(status='available',**pose_residual(p,q,prediction[i],prediction[i+1],k))
        else:
            delta=np.log(sample(prediction[i+1],q)/sample(prediction[i],p))
            row['temporal_depth']={'median_log_ratio':float(np.median(delta)),
                                   'median_abs_log_ratio':float(np.median(np.abs(delta))),
                                   'log_ratio_mad':float(np.median(np.abs(delta-np.median(delta))))}
            row.update(depth_residual(p,q,prediction[i],prediction[i+1],k))
        pairs.append(row)
    return {'version':VERSION if frame_scope=='development17' else 'input-consistency-prefix-v1',
            'task':task,'parameters':PARAMETERS,'pairs':pairs,
            'quality_score':None,'semantic_identity_verified':False,'gt_used':False,
            'assumptions':['RGB sparse tracks may include independently moving objects',
                           'Geometry uses nominal intrinsics; no GT calibration',
                           'Consistency does not establish task accuracy'],
            'wall_seconds':round(time.monotonic()-started,6)}
