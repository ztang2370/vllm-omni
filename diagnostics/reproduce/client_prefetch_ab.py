"""Serial serving A/B using the repository's original request sender and identical JSONL."""
import asyncio,hashlib,json,statistics,time,urllib.request,uuid
from pathlib import Path
import aiohttp
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncInput
from vllm_omni.benchmarks.patch.patch import async_request_openai_chat_omni_completions as request
ROOT=Path('/tmp/pr10491-overflow-opt-20261205')
import argparse,importlib.util
parser=argparse.ArgumentParser();parser.add_argument('--server',required=True);parser.add_argument('--mode',required=True,choices=('mooncake','two_level'));ARGS=parser.parse_args()
SERVER=ROOT/ARGS.server
spec=importlib.util.spec_from_file_location('telemetry_old','/tmp/pr10491-analyze-layout-ab-20261204.py');COUNTS=importlib.util.module_from_spec(spec);spec.loader.exec_module(COUNTS)
MODEL='/tmp/pr10491-model/26291f793822fb6be9555850f06dfe95f2d7e695'

def fetch(url,path):
    with urllib.request.urlopen(url,timeout=30) as response:path.write_bytes(response.read())

def drain(base):
    body=dict(model=MODEL,messages=[dict(role='user',content='Say yes.')],max_tokens=1,temperature=0,modalities=['text'],cache_salt=uuid.uuid4().hex)
    req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60) as response:response.read()

async def main():
    started=time.monotonic()
    while not (SERVER/'ready.json').exists():
        if time.monotonic()-started>600:raise TimeoutError('server did not enter diagnostic hold')
        await asyncio.sleep(1)
    ready=json.loads((SERVER/'ready.json').read_text());base=f"http://127.0.0.1:{ready['port']}"
    data=(SERVER/'mixed-c1-r1.jsonl').read_bytes();rows=[json.loads(x) for x in data.splitlines()]
    reference=json.loads((SERVER/'mixed-c1-r1.json').read_text());inputs=reference['input_lens']
    assert len(rows)==12
    summaries=[];reference_text=None;reference_audio=None
    prefix=int(json.loads((SERVER/'manifest.json').read_text())['prefix_tokens'])+16
    phases=[(ARGS.server+'-prefetch-old-a',False),(ARGS.server+'-prefetch-new-a',True),(ARGS.server+'-prefetch-old-b',False),(ARGS.server+'-prefetch-new-b',True)]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as session:
        for label,mib in phases:
            directory=ROOT/label;directory.mkdir(exist_ok=False)
            control=dict(label=label,kv_chunk_bytes=100663296,hs_assembly='into',hs_workers=2,promotion_pipeline=True,hs_prefetch=mib)
            (ROOT/'prefetch-control.json').write_text(json.dumps(control)+'\n')
            prime=[]
            for index,row in enumerate(rows):
                rfi=RequestFuncInput(prompt=row['prompt'],api_url=base+'/v1/chat/completions',prompt_len=inputs[index],output_len=32,model=MODEL,ignore_eos=True,request_id=f'rc-{label}-prime-{index}')
                out=await request(rfi,session)
                assert out.success and not out.error and out.output_tokens==32 and out.audio_duration>0
                prime.append(dict(success=out.success,ttft=out.ttft))
            (directory/'prime.json').write_text(json.dumps(prime,indent=2)+'\n')
            await asyncio.sleep(1.1);drain(base)
            for round_id in (1,2,3):
                name=f'mixed-c1-r{round_id}';(directory/(name+'.jsonl')).write_bytes(data)
                fetch(base+'/metrics',directory/(name+'-metrics-before.txt'))
                outputs=[];started=time.time()
                for index,row in enumerate(rows):
                    rfi=RequestFuncInput(prompt=row['prompt'],api_url=base+'/v1/chat/completions',prompt_len=inputs[index],output_len=32,model=MODEL,ignore_eos=True,request_id=f'rc-{label}-{round_id}-{index}')
                    out=await request(rfi,session)
                    record={k:getattr(out,k) for k in ('success','latency','output_tokens','ttft','audio_ttfp','audio_duration','audio_frames','error','generated_text','start_time','server_ttft','server_queue_time')}
                    outputs.append(record)
                    (directory/(name+'-partial.json')).write_text(json.dumps(outputs,indent=2)+'\n')
                    assert out.success and not out.error,(label,round_id,index,out.error)
                    assert out.output_tokens==32 and out.audio_duration>0,(label,round_id,index,out.output_tokens,out.audio_duration)
                result=dict(completed=len(outputs),failed=0,errors=[o['error'] for o in outputs],ttfts=[o['ttft'] for o in outputs],output_lens=[o['output_tokens'] for o in outputs],input_lens=inputs,generated_texts=[o['generated_text'] for o in outputs],request_audio_metrics=[dict(audio_duration_s=o['audio_duration']) for o in outputs],mean_ttft_ms=statistics.mean(o['ttft'] for o in outputs)*1000,mean_e2el_ms=statistics.mean(o['latency'] for o in outputs)*1000,mean_audio_ttfp_ms=statistics.mean(o['audio_ttfp'] for o in outputs)*1000,started_unix=started,finished_unix=time.time(),request_hash=hashlib.sha256(data).hexdigest(),control=control)
                (directory/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
                await asyncio.sleep(1.1);drain(base);fetch(base+'/metrics',directory/(name+'-metrics.txt'))
                counters=COUNTS.delta(directory,name)
                expected=(0.,12*prefix) if ARGS.mode=='mooncake' else (6*prefix,6*prefix)
                assert tuple(counters[k]for k in COUNTS.COUNTERS)==expected,(label,round_id,counters,expected)
                audio=[o['audio_duration']for o in outputs]
                if reference_text is None:reference_text=result['generated_texts'];reference_audio=audio
                assert result['generated_texts']==reference_text,(label,round_id,'text changed')
                assert audio==reference_audio,(label,round_id,'audio duration changed')
                summaries.append(dict(label=label,round=round_id,mean=result['mean_ttft_ms'],hot=statistics.mean(result['ttfts'][::2])*1000,overflow=statistics.mean(result['ttfts'][1::2])*1000))
                (ROOT/(ARGS.server+'-prefetch-summary.json')).write_text(json.dumps(summaries,indent=2)+'\n')
                print('AB',json.dumps(summaries[-1]),flush=True)
    print('AB COMPLETE',len(summaries)*12,'successful requests',flush=True)
if __name__=='__main__':asyncio.run(main())
