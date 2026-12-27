"""Freeze one compatibility session and two existing complete dev inputs."""
import argparse,copy,json,time
from pathlib import Path
from agent_video_bench.campaign import prepare
from agent_video_bench.common import load_json,write_json,digest,source_revision
from agent_video_bench.fixtures import make_samples

def main(root):
    old=Path('/data/agent-vision-bench/runs/agent-pilot-31')
    plan=load_json(old/'repair-01/rate-limit-01/nodes/03/node-plan.json')
    selected=[next(x for x in plan['pairs'] if x['id']==name) for name in ['V06-01','V09-01']]
    template=load_json(Path(selected[0]['campaigns'][1]['path'])/'locked.json')['config']
    deadline=time.time()+6*3600
    policy={'schema':'avb.control-relay.v1',
        'authorization_reference':'2026-12-16: GPT-6.3 Astra plus native Codex; small qualification run',
        'model':'us.openai.gpt-6.3-astra','api_cap_usd_micros':30_000_000,
        'maximum_model_requests':108,'allow_model_requests':True,'input_token_limit':180000,
        'output_token_limit':24000,'image_token_reserve':4096,'max_images_per_request':64,
        'request_wall_seconds':900,'deadline_epoch':deadline,
        'pricing':{k:template['pricing'][k] for k in ['input_usd_per_million','output_usd_per_million']}}
    write_json(root/'policy.json',policy,immutable=True)
    samples=make_samples(root/'compatibility-input',task_ids=['V08'])
    rows=[('compatibility',samples,None),*[(p['id'],[p['members'][0]['path']],p) for p in selected]]
    prepared=[]
    for name,paths,pair in rows:
        c=copy.deepcopy(template);compat=name=='compatibility';cap=6_000_000 if compat else 12_000_000
        c.update(name='native-codex-20261216-'+name.lower(),mode='compatibility' if compat else 'development',
                 native_codex_workspace=True,deadline_epoch=deadline,
                 authorization={'approved_by':'operator','reference':policy['authorization_reference'],'api_usd_micros':cap})
        c['limits'].update(campaign_usd_micros=cap,episode_usd_micros=cap,
            max_requests_per_episode=12 if compat else 48,api_concurrency=1,cpu_concurrency=2,
            max_images_per_request=64,max_observed_frames=256,max_image_presentations=3072,
            episode_wall_seconds=1200 if compat else 3600,code_wall_seconds=1200 if compat else 3600,
            controller_min_free_bytes=20*2**30)
        c['provider'].update(relay_policy_sha256=digest(policy))
        if compat:
            c['expert_plan']={}
            c['native_compatibility_instructions']=('This is a synthetic transport qualification, not a vision benchmark. '
                'Use native file editing to create a Python script that reads /task/input.json and its three frames, '
                'generates preview.png, and writes prediction.json with count equal to the number of input frames. '
                'Run it with your native command execution tool, view preview.png with your native image tool, '
                'then call avb validate and avb submit. All these operations must be actually performed. '
                'Keep the program and preview in /work. Do not use an external execution tool.')
        else:
            original=load_json(Path(pair['campaigns'][1]['path'])/'locked.json')['config']
            c['evaluation_contract_sha256']=original['evaluation_contract_sha256'];c['expert_plan']=original['expert_plan']
        path=root/'campaigns'/name
        locked=prepare(path,c,paths)
        prepared.append({'name':name,'path':str(path),'identity':locked['campaign'],
            'sample_sha256':[x['sha256'] for x in locked['samples']],'original_pair':pair})
    out={'schema':'avb.native-codex-pilot.v1','source_revision':source_revision(),'deadline_epoch':deadline,
         'api_concurrency':1,'policy_sha256':digest(policy),'rows':prepared,
         'formal_enabled':False,'automatic_paid_retry':False,'new_expert_forwards':0}
    write_json(root/'plan.json',out,immutable=True)
    print(json.dumps({'source_revision':source_revision(),'campaigns':[{k:v for k,v in x.items() if k!='original_pair'} for x in prepared],
                      'api_cap_usd_micros':30_000_000,'formal_enabled':False}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(a.root)
