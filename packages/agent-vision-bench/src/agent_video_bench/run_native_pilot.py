"""Run only the frozen compatibility and two-input native development pilot."""
import argparse,asyncio,json,os,time
from pathlib import Path
from agent_video_bench.campaign import controller_lock,open_campaign,seal
from agent_video_bench.common import load_json,write_json,file_hash,source_revision,Invalid
from agent_video_bench.runner import run_async
from agent_video_bench.pipeline import _execute

def configure_transport(root, plan):
    # The relay branch uses only the durable spool; HTTPS sentinel addresses
    # satisfy shared endpoint validation and are never contacted by the worker.
    from agent_video_bench.provider import deployment_endpoint,authentication_handle
    for row in plan['rows']:
        provider=load_json(Path(row['path'])/'locked.json')['config']['provider']
        if 'relay_spool_env' not in provider:
            raise Invalid('Native pilot workers must use the credential-local relay')
        os.environ[provider['relay_spool_env']]=str(root/'spool')
        os.environ[provider['endpoint_env']]='https://avb-relay.invalid/v1/responses'
        os.environ[provider['usage_endpoint_env']]='https://avb-relay.invalid/usage'
        deployment_endpoint(provider,'endpoint_env')
        deployment_endpoint(provider,'usage_endpoint_env')
        authentication_handle(provider)
    os.environ['AVB_PILOT_CODEX_BINARY']='/data/agent-vision-bench/tools/codex-0.177.4/codex'

async def run(root):
    plan=load_json(root/'plan.json')
    if plan['source_revision']!=source_revision() or plan['formal_enabled'] or plan['api_concurrency']!=1:
        raise Invalid('Only the exact native development pilot may run')
    configure_transport(root,plan)
    status={'phase':'prediction','state':'running','stage':None}
    async def pulse():
        while True:
            write_json(root/'heartbeat.json',{**status,'epoch':time.time(),'pid':os.getpid()})
            await asyncio.sleep(3)
    with controller_lock(root/'execution-lock'):
        heartbeat=asyncio.create_task(pulse())
        try:
            seals={};results={}
            for row in plan['rows']:
                status['stage']=row['name'];campaign=Path(row['path'])
                result=await run_async(campaign);results[row['name']]=result
                locked,ledger,_=open_campaign(campaign,load_samples=False)
                jobs=ledger.store.jobs(ledger.campaign)
                if ledger.blocked() or ledger.summary()['unresolved_requests']:
                    raise Invalid('Original native request requires accounting; no automatic retry')
                seal(campaign);seals[locked['campaign']]=file_hash(campaign/'prediction-seal.json')
                write_json(root/'prediction-status.json',{'results':results,'seals':seals,'epoch':time.time()})
                if row['name']=='compatibility':
                    if len(jobs)!=1 or jobs[0]['state']!='completed':
                        raise Invalid('Real native compatibility task did not complete; video jobs remain queued')
                    trial=campaign/'trials'/jobs[0]['id'];work=trial/'codex/work'
                    p=load_json(trial/'submission/prediction.json')
                    if p!={'count':3} or not list(work.glob('*.py')) or not (work/'preview.png').is_file():
                        raise Invalid('Compatibility program/output evidence is incomplete')
                    from agent_video_bench.provider import input_bound
                    images=[input_bound(load_json(x,max_bytes=64_000_000),4096)[1] for x in sorted((trial/'codex/client-requests').glob('*.json'))]
                    events=[json.loads(l) for l in (trial/'codex/stdout.jsonl').read_text().splitlines() if l.startswith('{')]
                    commands=sum(x.get('item',{}).get('type')=='command_execution' for x in events)
                    if not commands or max(images,default=0)<4:
                        raise Invalid('Native command execution and generated-image roundtrip must be observed')
                    write_json(root/'compatibility-result.json',{'completed':True,'native_commands':commands,
                        'images_per_request':images,'programs':[x.name for x in work.glob('*.py')],
                        'prediction':p,'preview_sha256':file_hash(work/'preview.png'),
                        'scientific_inputs':0,'real_model_requests':ledger.summary()['model_requests_completed']
                        if 'model_requests_completed' in ledger.summary() else None,
                        'ledger':ledger.summary()},immutable=True)
            release={'all_predictions_sealed':True,'seals':seals,'source_revision':source_revision(),'epoch':time.time()}
            write_json(root/'score-release.json',release,immutable=True)
            status['phase']='evaluation'
            for row in plan['rows']:
                if row['name']=='compatibility':continue
                name=row['name'];status['stage']=name;pair=row['original_pair'];base=root/'evaluations'/name
                steps=[{'kind':'expert_reuse','arguments':{'campaign':row['path'],
                    'original_campaign':pair['campaigns'][1]['path'],'original_results':pair['expert']['imported_b'],
                    'output':str(base/'experts')}},
                    {'kind':'evaluate','arguments':{'campaign':row['path'],'output':str(base/'score'),
                    'scorer_spec':pair['scorer_spec'],'annotations':pair['annotations'],'experts':[str(base/'experts')]}},
                    {'kind':'report','arguments':{'evaluation':str(base/'score/evaluation.json'),'output':str(base/'report')}}]
                for i,step in enumerate(steps):
                    step['id']=name+'.'+step['kind'];receipt=base/(step['kind']+'-receipt.json')
                    if not receipt.exists():
                        value=await asyncio.to_thread(lambda:asyncio.run(_execute(step,base/'operations')))
                        write_json(receipt,value,immutable=True)
            status.update(state='completed',stage=None)
            write_json(root/'result.json',{**status,'results':results,'seals':seals,'formal_started':False,
                'new_expert_forwards':0,'epoch':time.time()},immutable=True)
        except BaseException as e:
            status.update(state='needs_review',error_type=type(e).__name__,error=str(e)[:1000])
            write_json(root/'failures'/f'{time.time_ns()}.json',status,immutable=True)
            raise
        finally:
            heartbeat.cancel()
            try:await heartbeat
            except asyncio.CancelledError:pass
            write_json(root/'heartbeat.json',{**status,'epoch':time.time(),'pid':os.getpid()})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();asyncio.run(run(a.root))
