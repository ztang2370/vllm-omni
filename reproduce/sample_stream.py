"""Collect actual text/audio and received chunks after all timed measurements."""
import argparse,asyncio,base64,hashlib,html,io,json,re,time,urllib.request,uuid,wave
from pathlib import Path
from dataclasses import asdict
import aiohttp
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncInput
from vllm_omni.benchmarks.patch.patch import async_request_openai_chat_omni_completions as send,StreamedResponseHandler
from vllm_omni.benchmarks.audio_continuity import compute_continuity_stats

parser=argparse.ArgumentParser();parser.add_argument('--case',type=Path,required=True);parser.add_argument('--port',type=int,required=True);parser.add_argument('--model',required=True)
args=parser.parse_args();base=f'http://127.0.0.1:{args.port}'

def metrics(path):
    with urllib.request.urlopen(base+'/metrics',timeout=30)as response:path.write_bytes(response.read())

def drain():
    body=dict(model=args.model,messages=[dict(role='user',content='Say yes.')],max_tokens=1,temperature=0,modalities=['text'],cache_salt=uuid.uuid4().hex)
    req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=60)as response:response.read()

def hit_counts(path):
    result={'local':0.,'external':0.}
    for line in path.read_text().splitlines():
        match=re.match(r'^(vllm:(?:prefix_cache_hits_total|external_prefix_cache_hits_total))\{([^}]*)\}\s+([-+.\dEe]+)',line)
        if match and 'stage="0"'in match[2]:result['external'if'external_'in match[1]else'local']+=float(match[3])
    return result

class RecordingSession:
    def __init__(self,session,directory):self.session=session;self.directory=directory;self.chunks=[];self.started=None
    def post(self,**kwargs):
        (self.directory/'request.json').write_text(json.dumps(kwargs['json'],indent=2)+'\n')
        recorder=self;context=self.session.post(**kwargs)
        class Context:
            async def __aenter__(self):
                response=await context.__aenter__();recorder.started=time.perf_counter()
                class Content:
                    async def iter_any(self):
                        async for chunk in response.content.iter_any():
                            recorder.chunks.append((time.perf_counter(),bytes(chunk)))
                            yield chunk
                class Response:
                    content=Content()
                    def __getattr__(self,name):return getattr(response,name)
                return Response()
            async def __aexit__(self,*fields):return await context.__aexit__(*fields)
        return Context()

def save_audio(recorder,out,directory):
    (directory/'received.sse').write_bytes(b''.join(chunk for _,chunk in recorder.chunks))
    (directory/'transport-chunks.json').write_text(json.dumps([dict(arrival_s=t-out.start_time,nbytes=len(chunk))for t,chunk in recorder.chunks],indent=2)+'\n')
    handler=StreamedResponseHandler();audio=[];arrivals=[];sizes=[];params=None;done=False;terminal=[]
    chunk_dir=directory/'audio-chunks';chunk_dir.mkdir()
    for timestamp,chunk in recorder.chunks:
        for message in handler.add_chunk(chunk):
            if isinstance(message,bytes):message=message.decode('utf-8')
            if message.startswith(':'):continue
            content=message.removeprefix('data: ')
            if content=='[DONE]':done=True;continue
            event=json.loads(content)
            assert not event.get('error'),event.get('error')
            choices=event.get('choices')or[]
            for choice in choices:
                if choice.get('finish_reason')is not None:terminal.append(choice['finish_reason'])
            if event.get('modality')!='audio' or not choices:continue
            delta=choices[0].get('delta')or{};encoded=delta.get('content')or(delta.get('audio')or{}).get('data')
            if not encoded:continue
            raw=base64.b64decode(encoded);(chunk_dir/f'{len(audio):04d}.wav').write_bytes(raw)
            with wave.open(io.BytesIO(raw),'rb')as wav:
                current=(wav.getnchannels(),wav.getsampwidth(),wav.getframerate())
                if params is None:params=current
                assert current==params,'inconsistent streaming audio format'
                pcm=wav.readframes(wav.getnframes())
            audio.append(pcm);arrivals.append(timestamp-out.start_time);sizes.append(len(pcm))
    assert done and audio and params
    channels,width,rate=params;pcm=b''.join(audio)
    with wave.open(str(directory/'output.wav'),'wb')as wav:
        wav.setnchannels(channels);wav.setsampwidth(width);wav.setframerate(rate);wav.writeframes(pcm)
    frames=len(pcm)//(channels*width)
    assert frames==out.audio_frames,(frames,out.audio_frames)
    continuity=asdict(compute_continuity_stats(arrivals,sizes,rate,width,channels))
    record={k:getattr(out,k,None)for k in ('success','error','generated_text','output_tokens','ttft','latency','audio_ttfp','audio_duration','audio_frames','audio_rtf','stage_metrics','stage_durations','server_ttft','server_queue_time')}
    record.update(sample_rate=rate,channels=channels,sample_width=width,received_audio_chunks=len(audio),done=done,finish_reasons=terminal,continuity=continuity,output_sha256=hashlib.sha256((directory/'output.wav').read_bytes()).hexdigest(),scope='Untimed recorded output; excluded from benchmark timing populations. Model generated, with the same capped output budget as the timed trace.')
    (directory/'response.json').write_text(json.dumps(record,indent=2)+'\n');(directory/'output.txt').write_text(out.generated_text)
    return record

async def main():
    rows=[json.loads(line)for line in (args.case/'mixed-c1-r1.jsonl').read_text().splitlines()]
    lengths=json.loads((args.case/'mixed-c1-r1.json').read_text())['input_lens']
    directory=args.case/'samples';directory.mkdir(exist_ok=False)
    records=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900))as session:
        for i,row in enumerate(rows):
            result=await send(RequestFuncInput(prompt=row['prompt'],api_url=base+'/v1/chat/completions',prompt_len=lengths[i],output_len=32,model=args.model,ignore_eos=True,request_id=f'artifact-prime-{uuid.uuid4().hex}'),session)
            assert result.success and result.output_tokens==32 and result.audio_duration>0
        await asyncio.sleep(1.1);drain();await asyncio.sleep(.05)
        for index,label in ((0,'hot'),(1,'overflow')):
            output=directory/label;output.mkdir();metrics(output/'metrics-before.txt')
            recorder=RecordingSession(session,output)
            result=await send(RequestFuncInput(prompt=rows[index]['prompt'],api_url=base+'/v1/chat/completions',prompt_len=lengths[index],output_len=32,model=args.model,ignore_eos=True,request_id=f'artifact-{label}-{uuid.uuid4().hex}'),recorder)
            assert result.success and result.output_tokens==32 and result.audio_duration>0,(label,result.error)
            record=save_audio(recorder,result,output);record['label']=label;records.append(record)
            await asyncio.sleep(1.1);drain();await asyncio.sleep(.05);metrics(output/'metrics-after.txt')
            before=hit_counts(output/'metrics-before.txt');after=hit_counts(output/'metrics-after.txt')
            hits={k:after[k]-before[k]for k in before}
            manifest=json.loads((args.case/'manifest.json').read_text());tokens=int(manifest['prefix_tokens'])+16
            expected={'local':tokens if manifest['mode']in ('local','two_level')and label=='hot'else 0.,'external':tokens if manifest['mode']=='mooncake'or(manifest['mode']=='two_level'and label=='overflow')else 0.}
            assert hits==expected,(label,hits,expected)
            record['validated_lookup_hit_tokens']=hits
            (output/'response.json').write_text(json.dumps(record,indent=2)+'\n')
    manifest=json.loads((args.case/'manifest.json').read_text())
    parts=['<!doctype html><meta charset="utf-8"><title>Recorded Qwen3-Omni outputs</title><h1>Model-generated output samples</h1><p>These capped text/audio outputs were recorded after all timed rounds. They are generated outputs, not ground-truth references.</p>',f'<pre>{html.escape(json.dumps({k:manifest.get(k)for k in ("revision","mode","prefix_tokens","model_revision","output_tokens","audio_output_tokens")},indent=2))}</pre>']
    for record in records:
        label=record['label'];parts.append(f'<h2>{label}</h2><audio controls src="{label}/output.wav"></audio><pre>{html.escape(record["generated_text"])}</pre><p><a href="{label}/request.json">Exact request</a> · <a href="{label}/response.json">Response and continuity</a> · <a href="{label}/received.sse">Received SSE stream</a></p>')
    (directory/'index.html').write_text('\n'.join(parts));(directory/'index.json').write_text(json.dumps(records,indent=2)+'\n')
    print('OUTPUT_ARTIFACTS',args.case.name,len(records),'text/audio responses saved',flush=True)

if __name__=='__main__':asyncio.run(main())
