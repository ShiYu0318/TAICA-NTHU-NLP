"""Forward and reverse likelihood. OpenAI Codex, inspired by Coder-Reviewer.
https://arxiv.org/abs/2211.16490 . No language model training.
"""
import json,time,hashlib
from pathlib import Path
from lib import train,dev,test,neighbours
def pair(row,program):
    prompt=row['prompt'].split('Implement this Python function:')[0].strip()
    return prompt,program.strip()
def jobs(row,opts,mode):
    examples=[pair(r,r['code']) for r in reversed(neighbours(row,2))]
    if mode=='reviewer':
        prefix=''.join('### Python\n'+code+'\n### Task\n'+desc+'\n\n' for desc,code in examples)
        for o in opts:
            desc,code=pair(row,o['source'])
            yield prefix+'### Python\n'+code+'\n### Task\n',desc+'\n'
    elif mode=='coder':
        prefix=''.join('### Task\n'+desc+'\n### Python\n'+code+'\n\n' for desc,code in examples)
        for o in opts:
            desc,code=pair(row,o['source'])
            yield prefix+'### Task\n'+desc+'\n### Python\n',code+'\n'
    elif mode=='comment':
        prefix=''.join(code+'\n# '+desc+'\n\n' for desc,code in examples)
        for o in opts:
            desc,code=pair(row,o['source'])
            yield prefix+code+'\n#',' '+desc+'\n'
    else:raise ValueError(mode)
def plan(cases,mode):
    data={r['task_id']:r for r in train+dev+test}
    return [(c['task_id'],list(jobs(data[c['task_id']],c['options'],mode))) for c in cases]
def digest(pairs):
    return hashlib.sha256(json.dumps(pairs,ensure_ascii=True).encode()).hexdigest()
def compute(cases,folder,modes=('reviewer','coder','comment'),replay=True):
    folder=Path(folder)
    folder.mkdir(exist_ok=True)
    start=time.time()
    if not replay:
        from vllm import LLM,SamplingParams
        llm=LLM(model='Qwen/Qwen2.5-Coder-7B-Instruct',revision='c03e6d358207e414f1eca0bb1891e29f1db0e242',tensor_parallel_size=2,
                dtype='float16',max_model_len=3200,max_num_batched_tokens=1024,max_num_seqs=16,gpu_memory_utilization=.74,enforce_eager=True,trust_remote_code=False)
        tok=llm.get_tokenizer()
        encode=lambda s:tok.encode(s,add_special_tokens=False)
    result={}
    for mode in modes:
        path=folder/f'bidi_{mode}.json'
        pairs=plan(cases,mode)
        if not path.exists() and not replay:
            requests=[];index=[];values={k:[] for k,_ in pairs}
            for k,items in pairs:
                for prefix,target in items:
                    a=encode(prefix)[-2300:];b=encode(target)[:650]
                    assert a and b
                    index.append((k,len(a),b))
                    requests.append(dict(prompt_token_ids=a+b))
            outputs=llm.generate(requests,SamplingParams(max_tokens=1,temperature=0,prompt_logprobs=0),use_tqdm=False)
            for out,(k,startpos,tokens) in zip(outputs,index,strict=True):
                logs=[out.prompt_logprobs[startpos+i][t].logprob for i,t in enumerate(tokens)]
                values[k].append([sum(logs),len(logs)])
            path.write_text(json.dumps(dict(check=digest(pairs),scores=values),allow_nan=False))
            print('Completed',mode,len(requests),'elapsed',round(time.time()-start),flush=True)
        obj=json.loads(path.read_text())
        assert digest(pairs)==obj['check']
        result[mode]=obj['scores']
    return result
