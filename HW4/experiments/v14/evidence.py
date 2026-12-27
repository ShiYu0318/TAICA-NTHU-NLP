"""Score fixed V10 output groups with the same frozen Coder. AI assistance from OpenAI Codex.
No cross-task test features. Training examples are retrieved only from train.
"""
import sys,json,hashlib,time,random
from pathlib import Path
import numpy as np
from weights import coder
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

def render(r,opts):
    import lib
    calls=lib.calls(r)
    idx=[i for i in range(len(calls)) if len({str(lib.signature(o["outputs"][i])) for o in opts})>1][:3]
    return [(r['entry_point']+calls[i], [repr(o['outputs'][i]) for o in opts]) for i in idx]

def choices(r,opts,kind,order):
    letters="ABCDE"[:len(opts)]
    data=render(r,opts)
    s=r['prompt'].strip()+"\n"
    if kind=='program':
        s+="\n".join(f"Program {l}:\n```python\n{opts[j]['source'][:950]}\n```" for l,j in zip(letters,order))
    s+="\nActual calls and competing execution results. Tuples and sets are displayed as lists.\n"
    for call,vals in data:
        s+=call[:500]+"\n"+"\n".join(l+" = "+vals[j][:220] for l,j in zip(letters,order))+"\n"
    if kind=='author':
        import lib
        examples="".join(e["prompt"].strip()+"\n"+e['test_list'][0]+"\n\n" for e in reversed(lib.neighbours(r,2)))
        s="Examples of how the author writes tests:\n"+examples+"New problem:\n"+s
        s+="\nWhich letter gives the results the author intended? Infer the most natural Python return type, ordering and conventions from the task, signature, arguments and examples."
    else:
        s+="\nWhich letter is correct for all calls? Follow the task wording exactly, including ordering and return type."
    s+=" Answer with one letter from "+", ".join(letters)+"."
    return [dict(role="system",content="You review Python programming exercises. Select the most accurate solution."),dict(role="user",content=s)]

def stats(scores):
    z=np.asarray(scores,dtype=float)
    p=np.exp(z-z.max())
    return (p/p.sum()).tolist()

class Scorer:
    def __init__(self):
        mx.set_cache_limit(384*1024**2)
        self.model,self.tok=load(coder(local=True),lazy=True)
        self.letters=[self.encode(t) for t in "ABCDE"]
        assert all(len(t)==1 for t in self.letters)
        self.token_count=0
    def encode(self,t):
        return self.tok.encode(t,add_special_tokens=False)
    def forward(self,ids,count):
        cache=make_prompt_cache(self.model)
        self.token_count+=len(ids)
        step=256
        for i in range(0,len(ids),step):
            out=self.model.model(mx.array([ids[i:i+step]]),cache=cache)
            mx.eval(out)
        h=out[:,-1:,:]
        head=self.model.lm_head
        idx=mx.array([t[0] for t in self.letters[:count]])
        return (h.astype(mx.float32)@head.weight[idx].astype(mx.float32).T).reshape(-1).tolist()
    def ranking(self,r,opts,kind,pass_id):
        n=len(opts)
        order=list(range(n))
        random.Random(str(r['task_id'])+"-shuffle").shuffle(order)
        order=order[pass_id:]+order[:pass_id]
        prompt=self.tok.apply_chat_template(choices(r,opts,kind,order),tokenize=False,add_generation_prompt=True)
        logits=self.forward(self.encode(prompt),n)
        return [logits[order.index(j)] for j in range(n)]

def run(path,folder,split='label',modes=('outputs','program','author')):
    import lib
    rows={r['task_id']:r for r in lib.train+lib.dev+lib.test}
    cases=[r for r in json.loads(path.read_text()) if ('ok' in r['options'][0])==(split=='label')]
    model=None
    start=time.time()
    for kind in modes:
        dest=folder/f'{split}_{kind}.json'
        buf=json.loads(dest.read_text()) if dest.exists() else {}
        for i,c in enumerate(cases):
            key=c['task_id']
            opts=c['options']
            answer=buf.setdefault(key,[])
            for j in range(len(answer),len(opts)):
                if model is None:model=Scorer()
                answer.append(model.ranking(rows[key],opts,kind,j))
                dest.with_suffix('.tmp').write_text(json.dumps(buf))
                dest.with_suffix('.tmp').replace(dest)
            if model and (i<2 or i%5==4 or i==len(cases)-1):
                print(kind,i+1,len(cases),model.token_count,'tokens',round(time.time()-start,1),'seconds',round(mx.get_peak_memory()/1e9,2),'GB',flush=True)
if __name__=='__main__':
    here=Path(__file__).resolve().parent
    sys.path.insert(0,str(here.parent/'final'))
    work=here.parents[1]/'runs/resume'
    run(work/'replay10/runs/v10_cases.json',work/'v14',sys.argv[1],sys.argv[2:] or ['outputs','program','author'])
