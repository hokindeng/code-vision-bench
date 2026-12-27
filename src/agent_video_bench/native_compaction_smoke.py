"""Verify installed native CLI compaction transport with synthetic responses."""
import argparse,asyncio,json,time
from pathlib import Path
from .codex_runtime import prepare_client,run_client
from .common import write_json
from .codex_adapter import normalize_payload

async def main(root,binary):
    root.mkdir(parents=True,exist_ok=False);d=root/'client'
    prepare_client(d,binary=binary,model_alias='gpt-6.3-astra',prompt='Synthetic transport test. No paid model service.',
        images=[],native_input={'temporal_access':'offline','mounts':[]})
    (d/'task').mkdir();write_json(d/'task/input.json',{'synthetic':True})
    write_json(d/'inputs/native-mounts.json',{'mounts':[]},immutable=True)
    done=asyncio.Event();normal=0;compactions=0;requests=[];normalization=[]
    command="python -c 'import json;from pathlib import Path;Path(\"prediction.json\").write_text(json.dumps({\"count\":2}))'"
    codes=['text(await tools.exec_command('+json.dumps({'cmd':command})+'));',
        'text(await tools.mcp__avb__validate({}));text(await tools.mcp__avb__submit({}));']
    async def handle(v):
        nonlocal normal,compactions
        if v['method']=='tool':
            assert json.loads((d/'work/prediction.json').read_text())=={'count':2}
            if v['name']=='submit':done.set()
            return {'valid':True,'submitted':v['name']=='submit'}
        p=v['payload'];requests.append(p);n=len(requests);write_json(root/f'request-{n}.json',p,immutable=True)
        try:
            normalize_payload(p,model_alias='gpt-6.3-astra',service_model='us.openai.gpt-6.3-astra',output_tokens=24000,reasoning_effort='high')
            normalization.append({'accepted':True,'reasoning':p.get('reasoning')})
        except Exception as e:normalization.append({'accepted':False,'error':str(e),'reasoning':p.get('reasoning')})
        if n==2:
            # This CLI carries normal tool definitions in input items rather
            # than a top-level tools field. Detect the actual summary request.
            tail=next((x for x in reversed(p['input']) if x.get('role')=='user'),{})
            marker=json.dumps(tail).lower()
            assert any(word in marker for word in ['compac','summar','handoff']), 'No compaction instruction observed'
            compactions+=1
            output=[{'id':'msg_compact','type':'message','role':'assistant','status':'completed','content':[
                {'type':'output_text','text':'The program created /work/prediction.json with count 2. Next call avb validate and submit.','annotations':[]}]}]
            tokens=1000
        else:
            normal+=1;assert normal<=2,'Expected one normal continuation after compaction'
            output=[{'id':f'ctc_compact_{n}','type':'custom_tool_call','call_id':f'call_compact_{n}',
                'name':'exec','namespace':'functions','input':codes[normal-1],'status':'completed'}]
            tokens=160000 if normal==1 else 1000
        return {'id':f'resp_compact_fixture_{n}','object':'response','created_at':int(time.time()),'status':'completed',
            'model':'us.openai.gpt-6.3-astra','output':output,'usage':{'input_tokens':tokens,'output_tokens':50,'total_tokens':tokens+50}}
    result=await run_client(d,binary=binary,handler=handle,seconds=90,submitted=done)
    result.update(real_model_requests=0,normal_requests=normal,compaction_requests=compactions,
        completed=done.is_set(),normalization=normalization)
    write_json(root/'result.json',result,immutable=True);print(json.dumps(result))
    assert done.is_set() and compactions==1 and all(x['accepted'] for x in normalization)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--binary',type=Path,required=True)
    a=p.parse_args();asyncio.run(main(a.root,a.binary))
