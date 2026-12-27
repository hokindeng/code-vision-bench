"""Quality-blind source and sampled perceptual duplicate audit.

All frame identities are compared exactly. Perceptual screening uses a frozen
temporal sample and reports candidates; it is not proof of no training overlap.
No GT, model output, benchmark metric, or provider is read here.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.fft import dctn

from .common import Invalid,digest,file_hash,finite,inside,integer,load_json,write_json
from .manifest import Sample


def _fingerprint(path):
    with Image.open(path) as image:
        image=image.convert('RGB')
        thumb=np.asarray(image.resize((16,16),Image.Resampling.LANCZOS),dtype=np.float32)
        gray=np.asarray(image.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
        gradient=np.asarray(image.convert('L').resize((9,8),Image.Resampling.LANCZOS),dtype=np.float32)
    if float(gray.std())<8:
        return None
    low=dctn(gray,norm='ortho')[:8,:8].reshape(-1)
    low[0]=0
    bits=low>np.median(low[1:]);edges=(gradient[:,1:]>gradient[:,:-1]).reshape(-1)
    number=lambda flags:sum(int(value)<<i for i,value in enumerate(flags))
    return number(bits),number(edges),thumb


def audit(plan,output):
    fields={'schema','formal_samples','development_samples','exposed_source_families','source_selection_sha256',
            'maximum_perceptual_frames','perceptual_hamming_max','thumbnail_rmse_max',
            'minimum_temporal_matches','minimum_span_fraction','deadline_epoch'}
    if set(plan)!=fields or plan['schema']!='avb.source-audit-plan.v1':
        raise Invalid('An explicit quality-blind source audit plan is required')
    maximum=integer(plan['maximum_perceptual_frames'],'perceptual frames',4,128)
    distance=integer(plan['perceptual_hamming_max'],'perceptual Hamming distance',0,3)
    minimum=integer(plan['minimum_temporal_matches'],'temporal matches',2,maximum)
    rmse=finite(plan['thumbnail_rmse_max'],'thumbnail RMSE')
    span=finite(plan['minimum_span_fraction'],'temporal span')
    if not 0<rmse<=16 or not 0<span<=1 or not time.time()<plan['deadline_epoch']<float('inf'):
        raise Invalid('Finite source-audit thresholds and window are required')
    if not plan['formal_samples'] or not isinstance(plan['exposed_source_families'],list):
        raise Invalid('Explicit formal members and exposure inventory are required')
    if not isinstance(plan['source_selection_sha256'],str) or len(plan['source_selection_sha256'])!=64:
        raise Invalid('Bind the predeclared quality-independent selection')
    output=Path(output).absolute()
    if output.exists() or any(p.is_symlink() for p in [output,*output.parents]):
        raise Invalid('Use a new source audit output directory')
    def check_time():
        if time.time()>=plan['deadline_epoch']:raise TimeoutError('Finite source audit window elapsed')
    entries=[];seen=set()
    for role,key in [('formal','formal_samples'),('development','development_samples')]:
        for path in plan[key]:
            check_time();sample=Sample(path,verify_files=False)
            if (role,sample.sha256) in seen:
                if role=='formal':raise Invalid('Duplicate formal source audit sample')
                continue
            seen.add((role,sample.sha256))
            if (role=='formal')!=(sample.manifest['split'] in {'official-audit','sealed-confirmation'}):
                raise Invalid('Source audit development/formal role differs from its manifest')
            entries.append({'sample':sample,'role':role})
    exposed=set(plan['exposed_source_families'])
    exposed.update(e['sample'].manifest['source_family'] for e in entries if e['role']=='development')
    conflicts=[e['sample'].sha256 for e in entries if e['role']=='formal'
               and e['sample'].manifest['split']=='sealed-confirmation'
               and e['sample'].manifest['source_family'] in exposed]
    exact_index=defaultdict(set);fingerprints=[];frame_total=0
    for i,entry in enumerate(entries):
        check_time();sample=entry['sample'];frames=sample.manifest['frames'];frame_total+=len(frames)
        for frame in frames:exact_index[frame['sha256']].add(i)
        indices=sorted({round(j*(len(frames)-1)/(min(maximum,len(frames))-1)) for j in range(min(maximum,len(frames)))})
        for index in indices:
            check_time();frame=frames[index];path=inside(sample.root,frame['path'])
            if file_hash(path)!=frame['sha256']:raise Invalid('Audited public frame identity changed')
            fp=_fingerprint(path)
            if fp is not None:fingerprints.append((i,index,*fp))
    exact=defaultdict(int)
    for sources in exact_index.values():
        ordered=sorted(sources)
        for k,i in enumerate(ordered):
            for j in ordered[k+1:]:exact[i,j]+=1
    # <=3 differing bits guarantees one matching 16-bit band. This avoids
    # quadratic full-image comparisons while preserving this fixed threshold.
    bands=defaultdict(list);matches=defaultdict(set)
    for number,(i,frame,phash,dhash,thumb) in enumerate(fingerprints):
        check_time();candidates=set()
        for band in range(4):candidates.update(bands[band,(phash>>(band*16))&65535])
        for candidate in candidates:
            j,other_frame,p,d,t=fingerprints[candidate]
            if (i==j or entries[i]['sample'].manifest['source_family']==entries[j]['sample'].manifest['source_family']
                    or (phash^p).bit_count()>distance or (dhash^d).bit_count()>distance
                    or float(np.sqrt(np.mean((thumb-t)**2)))>rmse):continue
            a,b=sorted((i,j));pair=(frame,other_frame) if a==i else (other_frame,frame)
            matches[a,b].add(pair)
        for band in range(4):bands[band,(phash>>(band*16))&65535].append(number)
    candidates=[]
    for i,j in sorted(set(exact)|set(matches)):
        a,b=entries[i],entries[j]
        if a['role']==b['role']=='development':continue
        if a['sample'].manifest['source_family']==b['sample'].manifest['source_family']:continue
        pairs=matches.get((i,j),set());left={x for x,y in pairs};right={y for x,y in pairs}
        temporal=(len(left)>=minimum and len(right)>=minimum
            and (max(left)-min(left))/(len(a['sample'].manifest['frames'])-1)>=span
            and (max(right)-min(right))/(len(b['sample'].manifest['frames'])-1)>=span) if pairs else False
        if exact.get((i,j),0)>=minimum or temporal:
            candidates.append({'left_sample_sha256':a['sample'].sha256,'right_sample_sha256':b['sample'].sha256,
                'left_role':a['role'],'right_role':b['role'],
                'distinct_exact_frame_hashes':exact.get((i,j),0),
                'perceptual_frame_matches':len(pairs),'temporal_coverage_match':temporal,
                'frame_pairs':sorted(pairs)[:128],
                'reason':'Different declared source families require source review; no automatic relabeling or sample replacement'})
    samples=[{'sha256':e['sample'].sha256,'role':e['role'],
        **{k:e['sample'].manifest[k] for k in ['id','task_id','source_id','source_family','split']},
        'frames':len(e['sample'].manifest['frames'])} for e in entries]
    result={'schema':'avb.source-audit.v1','plan_sha256':digest(plan),'source_selection_sha256':plan['source_selection_sha256'],
        'samples':samples,'all_frame_records_compared':frame_total,'perceptual_frame_records':len(fingerprints),
        'confirmation_exposed_family_conflicts':conflicts,'unresolved_duplicate_candidates':candidates,
        'passed':not conflicts and not candidates,'quality_used_for_selection':False,
        'foundation_model_training_membership':'unknown',
        'limitations':['Perceptual checks sample frozen temporal positions; absence of a match does not establish absent overlap or training contamination.',
                      'All exact frame identities and declared original-source families are checked; repeated renderings and queries are clustered.'],
        'model_requests':0,'gpu_forwards':0}
    output.mkdir(mode=0o700);write_json(output/'plan.json',plan,immutable=True)
    write_json(output/'result.json',result,immutable=True)
    return result
