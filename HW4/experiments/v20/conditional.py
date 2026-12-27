"""Conditional likelihood of assertions and reference code. Same original model and training set.
OpenAI Codex. No external inference. Run from HW4.
"""
import sys,json,time,re,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'experiments/final'),str(root/'experiments/v14')]
from weights import coder
from lib import train,dev,test,signature,calls,neighbours
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
import numpy as np
store=root/'runs/resume'
def joined(r,opts,style,tokenizer):
    # Fixed templates, one task at a time. Only training examples supply correct outputs.
    def doc(e):
        d,h=e['prompt'].strip().split("Implement this Python function:\n")
        return h.strip()+'\n    """'+d.strip()+'"""\n    pass\n'
    def ex(e):return '# '+e['prompt'].strip().split('Implement this Python function:')[0].strip()+'\n'
    refs=neighbours(r,3)
    chosen=[i for i,v in enumerate(zip(*(o['outputs'] for o in opts),strict=True)) if len(set(map(signature,v)))>1][:3]
    def call(i):return r['entry_point']+re.sub(r",\s*\)$", ")", calls(r)[i])
    if style in ('doc','comment','raw','chat'):
        if style=='doc':
            prefix='\n'.join(doc(e)+'\n'.join(e['test_list'])+'\n' for e in refs[::-1])+doc(r)
        elif style=='comment':
            prefix='\n'.join(ex(e)+'\n'.join(e['test_list'])+'\n' for e in refs[::-1])+ex(r)
        elif style=='chat':
            msgs=[dict(role='system',content='Write unit tests in Python using assert statements. Return only assertions in the format shown.')]
            for e in refs[::-1]:
                msgs.extend([dict(role='user',content=e['prompt'].strip()),dict(role='assistant',content='\n'.join(e['test_list']))])
            msgs.append(dict(role='user',content=r['prompt'].strip()))
            prefix=tokenizer.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        else:prefix=doc(r)
        for i in chosen:
            yield prefix+'assert '+call(i)+' ==',[f" {o['outputs'][i]!r}\n" for o in opts]
    elif style=='impl':
        prefix=''.join(ex(e)+e['code'].strip()+'\n\n' for e in refs[::-1])+ex(r)
        yield prefix,[o['source'].strip()+'\n\n' for o in opts]
    elif style=='roundtrip':
        prefix=''.join(e['code'].strip()+'\n# Task: '+ex(e)[2:]+'\n' for e in refs[::-1])
        for o in opts:yield prefix+o['source'].strip()+'\n# Task:',[ex(r)[1:]]
    else:raise ValueError(style)

def run(split,modes):
    cases=json.loads((store/'replay12/runs/v12_cases.json').read_text())
    selected=[c for c in cases if ('ok' in c['options'][0])==(split=='label')]
    by_id={r['task_id']:r for r in train+dev+test}
    mx.set_cache_limit(256*1024**2)
    model,tok=load(coder(local=True),lazy=True)
    start=time.time()
    def encode(text):return tok.encode(text,add_special_tokens=False)
    def loss(src,targets):
        prefix=encode(src)[-2500:]
        cache=make_prompt_cache(model)
        for i in range(0,len(prefix)-1,256):
            output=model.model(mx.array([prefix[i:min(i+256,len(prefix)-1)]]),cache=cache)
            mx.eval(output)
        out=[]
        for text in targets:
            ids=encode(text)[:384]
            x=mx.array([[prefix[-1]]+ids[:-1]])
            y=mx.array(ids)
            hidden=model.model(x,cache=cache)
            values=[]
            for k in range(0,len(ids),64):
                logits=model.lm_head(hidden[0,k:k+64]).astype(mx.float32)
                nll=nn.losses.cross_entropy(logits,y[k:k+64])
                values.extend(nll.tolist())
            for c in cache:assert c.trim(len(ids))==len(ids)
            out.append([sum(values),len(values),values[0]])
        return out
    for mode in modes:
        dest=store/f'v20/{split}_{mode}.json'
        buf=json.loads(dest.read_text()) if dest.exists() else {}
        for i,case in enumerate(selected):
            k=case['task_id']
            if k in buf:continue
            row=by_id[k];opts=case['options']
            arr=[loss(prefix,ts) for prefix,ts in joined(row,opts,mode,tok)]
            if mode=='roundtrip':arr=[[entry[0] for entry in arr]]
            assert arr and all(len(t)==len(opts) for t in arr)
            assert np.isfinite(np.asarray(arr)).all()
            buf[k]=arr
            dest.with_suffix('.tmp').write_text(json.dumps(buf))
            dest.with_suffix('.tmp').replace(dest)
            if i==0 or i%10==9 or i+1==len(selected):print(mode,i+1,len(selected),round(time.time()-start),'s',round(mx.get_peak_memory()/1e9,2),'GB',flush=True)
if __name__=='__main__':run(sys.argv[1],sys.argv[2:])
