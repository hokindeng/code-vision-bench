"""Actual official CLI + native program + causal stream; zero paid requests."""
import argparse,asyncio,base64,json,time
from pathlib import Path
from types import SimpleNamespace
from .codex_runtime import prepare_client,run_client
from .common import write_json
from .fixtures import make_samples
from .manifest import Sample
from .native_causal import CausalStream
from .native_codex import validate_work,seal_work

async def main(root,binary,task_id='V02'):
    root.mkdir(parents=True,exist_ok=False)
    sample=Sample(make_samples(root/'data',[task_id])[0]);frame=sample.manifest['frames'][0]
    image='data:image/png;base64,'+base64.b64encode((sample.root/frame['path']).read_bytes()).decode()
    directory=root/'client'
    prepare_client(directory,binary=binary,model_alias='gpt-6.3-astra',prompt='Synthetic causal engineering only.',
        images=[image],native_input={'temporal_access':'causal','mounts':[]})
    operations=[]
    def operation(*args):
        operations.append(args);return ('causal:'+str(len(operations)),None)
    trial=SimpleNamespace(root=root/'trial',sample=sample,causal=True,job='engineering',owner='engineering',
        ledger=SimpleNamespace(check_active=lambda *a:None,complete_operation=lambda *a:None),
        _operation=operation,config={'code_revision':'engineering'},
        limits={'code_file_bytes':100000,'work_bytes':2**20})
    stream=CausalStream(trial,directory);trial.native_causal_stream=stream
    write_json(directory/'inputs/native-mounts.json',{'mounts':[]},immutable=True)
    program='''import sys,json
from pathlib import Path
from PIL import Image
sys.path.insert(0,'/input')
from native_stream import current,commit
v=current();seen=0
assert len(list(Path('/task/frames').iterdir()))==1
while v['frames']:
    f=v['current_frame'];assert f==seen
    assert len(list(Path('/task/frames').iterdir()))==f+1
    with Image.open(Path('/task')/v['frames'][0]['path']) as im:
        im.load();im.save('/work/preview.png')
    prediction={'box':[1,2,4,5]} if v['task_id']=='V02' else {'detections':[{'id':1,'box':[1,2,4,5],'score':0.5}]}
    v=commit(f,prediction);seen+=1
assert seen==v['frame_count']
assert Path('/work/prediction.json').is_file()
print('native causal program completed',seen)
'''
    command="cat > /work/track.py <<'PROGRAM'\n"+program+"\nPROGRAM\npython /work/track.py"
    codes=['text(await tools.exec_command('+json.dumps({'cmd':command,'max_output_tokens':1000})+'));',
        'image((await tools.view_image({path:"/work/preview.png"})).image_url);',
        'text(await tools.mcp__avb__validate({}));','text(await tools.mcp__avb__submit({}));']
    done=asyncio.Event();requests=[];tools=[]
    async def handle(value):
        if value['method']=='causal':
            return await asyncio.to_thread(stream.commit,value['frame'],value['prediction'])
        if value['method']=='tool':
            tools.append(value['name'])
            if value['name']=='validate':
                await asyncio.to_thread(validate_work,trial,directory/'work');return {'valid':True}
            assert value['name']=='submit'
            result=await asyncio.to_thread(seal_work,trial,directory/'work');done.set();return result
        requests.append(value['payload']);n=len(requests);assert n<=len(codes)
        return {'id':f'resp_causal_fixture_{n}','object':'response','created_at':int(time.time()),'status':'completed',
            'model':'us.openai.gpt-6.3-astra','output':[{'id':f'ctc_causal_{n}','type':'custom_tool_call',
                'call_id':f'call_causal_{n}','name':'exec','namespace':'functions','input':codes[n-1],'status':'completed'}],
            'usage':{'input_tokens':1,'output_tokens':1,'total_tokens':2}}
    result=await run_client(directory,binary=binary,handler=handle,seconds=90,submitted=done)
    result.update(task_id=task_id,real_model_requests=0,synthetic_messages=len(requests),tools=tools,
        completed=done.is_set(),causal=stream.verify(directory/'work') if done.is_set() else None)
    write_json(root/'result.json',result,immutable=True);print(json.dumps(result))
    if not done.is_set():print((directory/'stdout.jsonl').read_text()[-8000:])
    assert done.is_set() and result['causal']['frames_committed']==3

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--task',choices=['V02','V03'],default='V02');a=p.parse_args();asyncio.run(main(a.root,a.binary,a.task))
