"""Cyclic evaluation and reverse likelihood. Implementation by OpenAI Codex.
Position sensitivity https://arxiv.org/abs/2308.11483
Reverse scoring https://arxiv.org/abs/2211.16490
"""
from pathlib import Path
from lib import train,dev,test,signature,neighbours,calls
import json,time,hashlib
def question(row,opts):
    idx=[i for i,vals in enumerate(zip(*(o['outputs'] for o in opts),strict=True)) if len({signature(v) for v in vals})>1][:3]
    def show(x):return json.dumps(x,ensure_ascii=False)[:250]
    args=calls(row)
    user=row['prompt'].strip()+'\nCalls in order:\n'+'\n'.join((row['entry_point']+args[i])[:420] for i in idx)
    answers=[' | '.join(show(o['outputs'][i]) for i in idx) for o in opts]
    return user,answers
def generate(row,opts,mode):
    if mode=='cycle':
        user,answers=question(row,opts)
        system='You are checking Python programs. Select the output sequence that best matches the task and all listed calls. Values are JSON representations. Tuples appear as lists. Reply with only the option letter.'
        n=len(opts)
        for shift in range(n):
            perm=[(j+shift)%n for j in range(n)]
            prompt=user+'\nSelect one sequence. The separator between calls is |.\n'+'\n'.join(chr(65+i)+'. '+answers[j] for i,j in enumerate(perm))
            yield [{'role':'system','content':system},{'role':'user','content':prompt}],[(j,chr(65+i)) for i,j in enumerate(perm)]
    elif mode=='reverse':
        desc=lambda x:x['prompt'].split('Implement this Python function:')[0].strip()
        context=[dict(role='system',content='Write the original one-sentence exercise that the given Python code solves. Follow the examples.')]
        for x in reversed(neighbours(row,2)):
            context.extend([dict(role='user',content=x['code'].strip()),dict(role='assistant',content=desc(x))])
        for j,o in enumerate(opts):
            yield [*context,dict(role='user',content=o['source'].strip())],[(j,desc(row))]
    elif mode=='check':
        for j,o in enumerate(opts):
            prompt=row['prompt'].strip()+'\n\nCandidate implementation:\n'+o['source'].strip()[:2300]
            yield [dict(role='system',content="Determine whether this implementation solves the exercise as specified, including the intended return type, corner cases and ordering. Answer Yes or No only."),dict(role='user',content=prompt)],[(j,'Yes'),(j,'No')]
    else:raise ValueError(mode)
def batches(cases,mode):
    table={r['task_id']:r for r in train+dev+test}
    return [(r['task_id'],list(generate(table[r['task_id']],r['options'],mode))) for r in cases]
def fingerprint(pairs):
    return hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
def calculate(cases,folder,stages=('reverse','cycle','check'),replay=True,budget=6000):
    folder=Path(folder)
    folder.mkdir(exist_ok=True)
    result={}
    start=time.time()
    if not replay:
        from vllm import LLM,SamplingParams
        llm=LLM(model='Qwen/Qwen3.5-9B',revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',tensor_parallel_size=2,
                dtype='float16',max_model_len=4096,max_num_batched_tokens=1024,max_num_seqs=16,gpu_memory_utilization=.76,
                enforce_eager=True,trust_remote_code=False,limit_mm_per_prompt={'image':0,'video':0})
        tok=llm.get_tokenizer()
        encode=lambda s:tok.encode(s,add_special_tokens=False)
    rate=0.
    for mode in stages:
        f=folder/f'cal_{mode}.json'
        pairs=batches(cases,mode)
        if not f.exists() and not replay:
            since=time.time()
            data={k:[] for k,_ in pairs}
            index=[];jobs=[]
            for k,groups in pairs:
                for prompt,targets in groups:
                    text=tok.apply_chat_template(prompt,tokenize=False,enable_thinking=False,add_generation_prompt=True)
                    a=encode(text)[-3450:]
                    for j,answer in targets:
                        b=encode(answer)[:480]
                        assert len(a)>0 and len(b)>0
                        index.append((k,j,len(a),b))
                        jobs.append(dict(prompt_token_ids=a+b))
            tokens=sum(len(job['prompt_token_ids']) for job in jobs)
            print('Start',mode,len(jobs),tokens,round(time.time()-start),'s',flush=True)
            if rate and time.time()-start+tokens*rate*1.12>budget:break
            for lo in range(0,len(jobs),750):
                outputs=llm.generate(jobs[lo:lo+750],SamplingParams(max_tokens=1,temperature=0,prompt_logprobs=0),use_tqdm=False)
                for out,(key,j,n,target) in zip(outputs,index[lo:lo+750],strict=True):
                    score=sum(out.prompt_logprobs[n+i][t].logprob for i,t in enumerate(target))
                    data[key].append([j,score,len(target)])
                print('Scored',mode,lo+len(outputs),'elapsed',round(time.time()-start),flush=True)
            rate=(time.time()-since)/tokens
            f.write_text(json.dumps(dict(order=fingerprint(pairs),scores=data),allow_nan=False))
            print('Done',mode,round(time.time()-since),'seconds',flush=True)
        obj=json.loads(f.read_text())
        assert obj['order']==fingerprint(pairs)
        for k,groups in pairs:
            assert [j for q,targets in groups for j,_ in targets]==[i for i,s,n in obj['scores'][k]]
        result[mode]=obj['scores']
    return result
