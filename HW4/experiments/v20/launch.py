"""Build a private T4 reranking run with the same Coder weights. Codex."""
from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
work=here.parents[1]/'runs/resume'
out=work/'full20';out.mkdir(exist_ok=True)
meta=json.loads((work/'full17/kernel-metadata.json').read_text())
meta.update(id='shiyu0318/hw4-v20-conditional',title='HW4 V20 Conditional',is_private=True)
book=json.loads((work/'full17/full.ipynb').read_text())
cells=book['cells']
src=(here/'conditional.py').read_text()
templates=src[src.index('def joined'):src.index('def run(')]
worker='''# Teacher-forced log likelihood. OpenAI Codex.
import re, json, time
from pathlib import Path
from lib import train,dev,test,signature,calls,neighbours
from vllm import LLM, SamplingParams
'''+templates+'''
def compute(path,modes,hours,labels_only):
    start=time.time()
    by_id={r['task_id']:r for r in train+dev+test}
    cases=json.loads(path.read_text())
    if labels_only:cases=[c for c in cases if 'ok' in c['options'][0]]
    llm=LLM(model="Qwen/Qwen2.5-Coder-7B-Instruct",revision="c03e6d358207e414f1eca0bb1891e29f1db0e242",tensor_parallel_size=2,
            dtype="float16",max_model_len=3200,max_num_batched_tokens=1024,max_num_seqs=16,gpu_memory_utilization=.74,enforce_eager=True,trust_remote_code=False)
    tok=llm.get_tokenizer()
    encode=lambda t:tok.encode(t,add_special_tokens=False)
    folder=Path("runs");folder.mkdir(exist_ok=True)
    longest=0.
    for mode in modes:
        for part in ('label','test'):
            if labels_only and part=='test':continue
            dest=folder/f'v20_{part}_{mode}.json'
            if dest.exists():continue
            if time.time()-start+longest*1.18>hours*3600:return
            then=time.time()
            buf={};jobs=[];index=[]
            for c in cases:
                if ('ok' in c['options'][0])!=(part=='label'):continue
                key=c['task_id'];buf[key]=[]
                for prefix,tgts in joined(by_id[key],c['options'],mode,tok):
                    p=encode(prefix)[-2500:]
                    entry=[];buf[key].append(entry)
                    for t in tgts:
                        target=encode(t)[:384]
                        index.append((entry,len(p),target))
                        jobs.append(dict(prompt_token_ids=p+target))
            res=llm.generate(jobs,SamplingParams(max_tokens=1,temperature=0,prompt_logprobs=0),use_tqdm=False)
            for r,(entry,n,target) in zip(res,index,strict=True):
                nll=[-r.prompt_logprobs[n+i][t].logprob for i,t in enumerate(target)]
                entry.append([sum(nll),len(nll),nll[0]])
            if mode=='roundtrip':buf={k:[[v[0] for v in vv]] for k,vv in buf.items()}
            dest.write_text(json.dumps(buf,allow_nan=False))
            dt=time.time()-then
            longest=max(longest,dt)
            print(dest,len(buf),len(jobs),round(dt),'seconds',flush=True)
'''
compile(worker,'conditional_gpu.py','exec')
cells[2]['source']=('%%writefile conditional_gpu.py\n'+worker).splitlines(True)
hours=float(sys.argv[1]) if len(sys.argv)>1 else 0.5
cells[3]['source']=['import conditional_gpu\n',f'conditional_gpu.compute(source,["raw","doc","comment","chat","impl","roundtrip"],{hours},False)']
book['cells']=cells[:4]
lib=(work/'smoke/lib.py').read_text()
book['cells'].insert(1,dict(cell_type='code',metadata={},id='write-lib',outputs=[],execution_count=None,source=('%%writefile lib.py\n'+lib).splitlines(True)))
book['cells']=[c for c in book['cells'] if c['id']!='full-1']
assert len(book['cells'])==4
(out/'kernel-metadata.json').write_text(json.dumps(meta,indent=1))
(out/'full.ipynb').write_text(json.dumps(book))
