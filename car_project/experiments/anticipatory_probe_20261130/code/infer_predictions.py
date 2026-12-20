import hashlib,json,os,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parent.parent
def write(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,indent=2));t.replace(p)
def main():
    os.environ['HF_HUB_OFFLINE']='1';os.environ['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
    from vllm import LLM,SamplingParams
    from vllm.sampling_params import GuidedDecodingParams
    from transformers import AutoTokenizer
    from prediction_protocol import MODES,prepare,parse,PROTOCOL_HASH
    out=R/'predictions';out.mkdir(exist_ok=True);manifest=json.loads((R/'manifest.json').read_text());tasks=[]
    for job in manifest['dataset_jobs']:
        assert (Path(job['out'])/'complete.json').exists()
        for seed in job['seeds']:
            f=Path(job['out'])/f'{seed}.json';row=json.loads(f.read_text())
            if row['anchor']:
                for mode in MODES:
                    dest=out/mode/f'{seed}.json'
                    if not dest.exists():tasks.append((row,mode,dest,f))
    if not tasks:write(out/'complete.json',dict(finished=time.time(),pending=0));return
    model='/vepfs-C区/bowenjing/mojoco/models/Qwen3-14B';tok=AutoTokenizer.from_pretrained(model,local_files_only=True,trust_remote_code=False)
    write(out/'status.json',dict(phase='loading_model',pending=len(tasks),gpus=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid()))
    llm=LLM(model=model,dtype='bfloat16',tensor_parallel_size=4,max_model_len=6144,gpu_memory_utilization=.38,max_num_seqs=8,max_num_batched_tokens=4096,
        enable_prefix_caching=True,enforce_eager=True,disable_log_stats=True,trust_remote_code=False,seed=20261130)
    write(out/'ready.json',dict(model=model,gpus=os.environ.get('CUDA_VISIBLE_DEVICES'),tp=4,memory_fraction=.38,protocol_hash=PROTOCOL_HASH,thinking=False,temperature=0,time=time.time()))
    done=invalid=0;start=time.monotonic()
    for offset in range(0,len(tasks),8):
        chunk=tasks[offset:offset+8];prompts=[];params=[];maps=[]
        for row,mode,dest,f in chunk:
            msgs,schema,mapping=prepare(row,mode);prompt=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            assert len(tok.encode(prompt))+384<=6144,'Input exceeds frozen context budget';prompts.append(prompt);maps.append(mapping)
            params.append(SamplingParams(temperature=0,max_tokens=384,guided_decoding=GuidedDecodingParams(json=schema)))
        t=time.monotonic();responses=llm.generate(prompts,params,use_tqdm=False);elapsed=time.monotonic()-t
        for (row,mode,dest,f),result,mapping,prompt in zip(chunk,responses,maps,prompts):
            raw=result.outputs[0].text
            try:answer=parse(raw,mapping);error=None
            except Exception as e:answer=None;error=repr(e);invalid+=1
            write(dest,dict(seed=row['seed'],tier=row['tier'],stage=row['stage'],cohort=row['cohort'],mode=mode,answer=answer,error=error,raw=raw,
                input_hash=hashlib.sha256(prompt.encode()).hexdigest(),input_tokens=len(result.prompt_token_ids),output_tokens=len(result.outputs[0].token_ids),
                amortized_batch_seconds=elapsed/len(chunk),source=str(f),protocol_hash=PROTOCOL_HASH));done+=1
        write(out/'status.json',dict(phase='running',completed=done,total=len(tasks),invalid=invalid,seconds=time.monotonic()-start,pid=os.getpid()))
        if offset==0:
            assert invalid==0,'Initial real-Qwen output/schema preflight failed';write(out/'real_qwen_preflight.json',dict(passed=True,queries=len(chunk),protocol_hash=PROTOCOL_HASH))
    write(out/'complete.json',dict(finished=time.time(),completed=done,invalid=invalid,seconds=time.monotonic()-start))
if __name__=='__main__':
    try:main()
    except BaseException:write(R/'predictions/failed.json',dict(traceback=traceback.format_exc()));raise
