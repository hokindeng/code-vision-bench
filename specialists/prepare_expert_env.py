"""Prepare a separate pinned inference environment; never change an active one.

The trusted plan names a previously accepted package-only environment to copy.
No model is loaded, no training runs, and deployment credentials are not copied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ENVIRONMENT = """import importlib.metadata,json,platform,sys
print(json.dumps({'python':platform.python_version(),'prefix':sys.prefix,'packages':dict(sorted((d.metadata['Name'].lower().replace('_','-'),d.version) for d in importlib.metadata.distributions() if d.metadata.get('Name')))},sort_keys=True))
"""


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def save(path, obj):
    temp=path.with_suffix('.writing')
    with temp.open('w') as stream:
        json.dump(obj,stream,sort_keys=True);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temp,path)


def run(plan, target):
    if plan.get('schema')!='avb.expert-environment.v1':raise ValueError('Explicit environment plan required')
    base=Path(plan['base']).absolute();target=Path(target).absolute()
    if base==target or target in base.parents or base in target.parents:raise ValueError('Separate environment root required')
    if any(p.is_symlink() for p in [base,target,*base.parents,*target.parents]):raise ValueError('Environment root must not follow symlinks')
    identity={'plan_sha256':digest(plan),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    receipt=target.parent/(target.name+'-preparation.json')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if old['identity']!=identity:raise ValueError('Environment preparation identity changed')
        if old['state']=='completed':
            current=json.loads(subprocess.check_output([str(target/'bin/python'),'-c',ENVIRONMENT]))
            if current!=old['environment']:raise ValueError('Completed expert environment changed')
            return old
        raise ValueError('Previous environment preparation needs explicit diagnosis; no blind repeat')
    if target.exists():raise ValueError('New private environment path required')
    current=json.loads(subprocess.check_output([str(base/'bin/python'),'-c',ENVIRONMENT]))
    original={k:v for k,v in current.items() if k!='prefix'}
    if digest(original)!=plan['base_environment_sha256']:raise ValueError('Accepted base environment differs')
    if shutil.disk_usage(target.parent).free<plan['reserve_free_bytes']+plan['maximum_environment_bytes']:
        raise ValueError('Insufficient environment preparation capacity')
    state={'identity':identity,'state':'copying','started_epoch':time.time(),'new_model_requests':0,'new_gpu_forwards':0}
    save(receipt,state)
    shutil.copytree(base,target,symlinks=True)
    state['state']='installing';save(receipt,state)
    environment={**os.environ,'PIP_CONFIG_FILE':'/dev/null','PIP_INDEX_URL':'https://pypi.org/simple',
                 'PIP_EXTRA_INDEX_URL':'','PIP_DISABLE_PIP_VERSION_CHECK':'1','PYTHONNOUSERSITE':'1'}
    for index,group in enumerate(plan['install_groups']):
        if not group['packages'] or any('==' not in x or any(c in x for c in ('/','@',' ')) for x in group['packages']):
            raise ValueError('Exact public package versions required')
        command=[str(target/'bin/python'),'-m','pip','install','--index-url','https://pypi.org/simple',
                 '--report',str(target.parent/(target.name+f'-pip-{index}.json'))]
        if group.get('no_dependencies'):command.append('--no-deps')
        command+=group['packages']
        with (target.parent/(target.name+f'-pip-{index}.log')).open('w') as log:
            subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,
                           timeout=max(1,plan['deadline_epoch']-time.time()))
    result=json.loads(subprocess.check_output([str(target/'bin/python'),'-c',ENVIRONMENT],env=environment))
    if result['prefix']!=str(target):raise ValueError('Copied interpreter did not bind its new environment')
    # Keep dependency diagnostics, including deliberately substituted headless
    # OpenCV. The accepted inference imports are checked separately, offline.
    check=subprocess.run([str(target/'bin/python'),'-m','pip','check'],env=environment,capture_output=True,text=True)
    state.update(state='completed',ended_epoch=time.time(),environment=result,
                 environment_sha256=digest({k:v for k,v in result.items() if k!='prefix'}),
                 dependency_check={'returncode':check.returncode,'output':check.stdout},
                 inference_accepted=False)
    save(receipt,state)
    return state


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=run(json.loads(args.plan.read_text()),args.output)
    print(json.dumps({k:v for k,v in result.items() if k not in {'environment','dependency_check'}}))
