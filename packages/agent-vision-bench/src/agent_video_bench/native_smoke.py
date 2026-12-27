"""Native Codex tool/namespace integration test; no external model calls."""
import argparse,asyncio,io,base64,json,os,sys,time
from pathlib import Path
from PIL import Image
from agent_video_bench.codex_runtime import prepare_client,run_client
from agent_video_bench.common import write_json,digest,file_hash
from agent_video_bench.provider import input_bound

async def main(root,binary):
    root.mkdir(parents=True,exist_ok=False)
    b=io.BytesIO();Image.new('RGB',(16,16),'red').save(b,format='PNG')
    first='data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
    prepare_client(root/'client',binary=binary,model_alias='gpt-6.3-astra',
        prompt='Synthetic native-tool engineering test. No model service is contacted.',images=[first],
        native_input={'temporal_access':'offline','mounts':[]})
    (root/'client/task').mkdir()
    write_json(root/'client/task/input.json',{'synthetic':True})
    write_json(root/'client/inputs/native-mounts.json',{'mounts':[]},immutable=True)
    done=asyncio.Event();requests=[];calls=[]
    codes=[
        'text(ALL_TOOLS.filter(t => /exec_command|view_image|apply_patch/.test(t.name)));',
        '''text(await tools.exec_command({cmd:"python -c \\\"from PIL import Image; import numpy, cv2; from pathlib import Path; Image.new('RGB',(24,24),'green').save('probe.png'); Path('prediction.json').write_text('{\\\\\\\"count\\\\\\\":2}'); assert not Path('/home/ubuntu').exists(); assert not Path('/data/agent-vision-bench/models').exists(); print('native-shell-ok')\\\"",max_output_tokens:1000}));''',
        'image((await tools.view_image({path:"/work/probe.png"})).image_url);',
        'text(await tools.mcp__avb__validate({}));',
        'text(await tools.mcp__avb__submit({}));',
    ]
    async def handle(v):
        if v['method']=='tool':
            calls.append(v['name'])
            if v['name']=='validate':
                assert json.loads((root/'client/work/prediction.json').read_text())=={'count':2}
                assert (root/'client/work/probe.png').is_file()
                return {'valid':True}
            assert v['name']=='submit' and calls==['validate','submit']
            done.set();return {'submitted':True}
        p=v['payload'];requests.append(p);n=len(requests)
        write_json(root/f'request-{n}.json',p,immutable=True)
        if n>len(codes):raise RuntimeError('Synthetic native sequence exhausted')
        return {'id':f'resp_native_fixture_{n}','object':'response','created_at':int(time.time()),'status':'completed',
            'model':'us.openai.gpt-6.3-astra','output':[{'id':f'ctc_native_{n}','type':'custom_tool_call',
            'call_id':f'call_native_{n}','name':'exec','namespace':'functions','input':codes[n-1],'status':'completed'}],
            'usage':{'input_tokens':1,'output_tokens':1,'total_tokens':2,'input_tokens_details':{'cached_tokens':0},'output_tokens_details':{'reasoning_tokens':0}}}
    result=await run_client(root/'client',binary=binary,handler=handle,seconds=90,submitted=done)
    result.update(real_model_requests=0,synthetic_messages=len(requests),tools=calls,
                  images_per_message=[input_bound(p,4096)[1] for p in requests],
                  completed=done.is_set())
    write_json(root/'result.json',result,immutable=True)
    print(json.dumps(result))
    if not done.is_set():print((root/'client/stdout.jsonl').read_text()[-14000:])
    assert done.is_set() and result['images_per_message']==[1,1,1,2,2]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--binary',type=Path,required=True)
    a=p.parse_args();asyncio.run(main(a.root,a.binary))
