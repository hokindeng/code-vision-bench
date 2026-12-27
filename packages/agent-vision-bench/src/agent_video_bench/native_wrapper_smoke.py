"""Exercise the complete native trial adapter with an explicit fake model API."""
import argparse,asyncio,json,os,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from . import native_codex
from .common import file_hash,write_json,load_json,LimitReached
from .fixtures import make_samples
from .manifest import Sample
from .trial import Trial

async def main(root,binary,mode):
    root.mkdir(parents=True,exist_ok=False);causal=mode=='causal';one_pass=mode.startswith('one-pass')
    sample=Sample(make_samples(root/'data',['V02' if causal else 'V08'])[0]);started=time.time();calls=[];ops=[]
    ledger=SimpleNamespace(check_active=lambda *a:None,complete_operation=lambda *a:None,
        row=lambda *a:{'started':started},job_usage=lambda *a:{'usd_micros':len(calls)*100000,'agent_calls':len(calls)})
    def operation(*args):ops.append(args);return ('native:'+str(len(ops)),None)
    os.environ['AVB_WRAPPER_SMOKE_BINARY']=str(binary)
    trial=SimpleNamespace(root=root/'trial',sample=sample,causal=causal,job='engineering',owner='engineering',
        model_step=0,ledger=ledger,_operation=operation,definition={'arm':'one_pass' if one_pass else 'native'},
        limits={'code_file_bytes':96_000_000,'work_bytes':2**30,'episode_wall_seconds':120,
            'request_output_token_limit':24000,'image_token_reserve':4096,'trial_artifact_bytes':2**30,
            'episode_usd_micros':24_000_000,'max_requests_per_episode':48},
        config={'mode':'synthetic','code_revision':'engineering','deadline_epoch':started+120,
            'provider':{'model':'us.openai.gpt-6.3-astra'},'generation':{'reasoning_effort':'high'},
            'pricing':{'input_usd_per_million':19.8,'output_usd_per_million':44},
            'codex_runtime':{'binary_env':'AVB_WRAPPER_SMOKE_BINARY','binary_sha256':file_hash(binary),
                'host_sha256':file_hash(binary.with_name('codex-code-mode-host')),'model_alias':'gpt-6.3-astra'}})
    trial.root.mkdir();trial.initial_message=lambda:Trial.initial_message(trial)
    trial.verify_submission=lambda:Trial.verify_submission(trial)
    program="""import json,sys
from pathlib import Path
budget=json.loads(Path('/task/budget.json').read_text())
assert budget['completed_model_requests']==1
assert budget['remaining_allowance_usd']==23.9
"""
    if causal:
        program+="""sys.path.insert(0,'/input')
from native_stream import current,commit
v=current()
while v['frames']:v=commit(v['current_frame'],{'box':[1,2,4,5]})
"""
    else:program+="Path('/work/prediction.json').write_text(json.dumps({'count':3}))\n"
    command="cat > /work/solution.py <<'PROGRAM'\n"+program+"\nPROGRAM\npython /work/solution.py"
    codes=['text(await tools.exec_command('+json.dumps({'cmd':command,'max_output_tokens':1000})+'));',
        'text(await tools.mcp__avb__validate({}));text(await tools.mcp__avb__submit({}));']
    if one_pass:codes=[''.join(codes)]
    if mode=='one-pass-refusal':codes=['text(await tools.exec_command({cmd:"true"}));']
    class FakeAPI:
        def __init__(self,*a,**kw):pass
        async def generate_payload(self,payload,*,raw_result):
            calls.append(payload);trial.model_step+=1;n=len(calls);assert n<=len(codes)
            return {'id':f'resp_wrapper_{n}','object':'response','created_at':int(time.time()),'status':'completed',
                'model':'us.openai.gpt-6.3-astra','output':[{'id':f'ctc_wrapper_{n}','type':'custom_tool_call',
                    'call_id':f'call_wrapper_{n}','name':'exec','namespace':'functions','input':codes[n-1],'status':'completed'}],
                'usage':{'input_tokens':1,'output_tokens':1,'total_tokens':2}}
    expected_failure=False
    with patch.object(native_codex,'MeteredModelAPI',FakeAPI):
        try:result=await native_codex.run_native_trial(trial)
        except LimitReached:
            assert mode=='one-pass-refusal' and len(calls)==1
            expected_failure=True;result=load_json(trial.root/'codex/result.json')
    if not expected_failure:
        assert (trial.root/'submission-seal.json').exists()
        if one_pass:assert len(calls)==1
    result.update(mode=mode,real_model_requests=0,synthetic_responses=len(calls),
        expected_single_request_refusal=expected_failure,submission=(trial.root/'submission-seal.json').exists(),
        final_budget=load_json(trial.root/'codex/task/budget.json'))
    write_json(root/'result.json',result,immutable=True);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--mode',choices=['offline','causal','one-pass','one-pass-refusal'],required=True)
    a=p.parse_args();asyncio.run(main(a.root,a.binary,a.mode))
