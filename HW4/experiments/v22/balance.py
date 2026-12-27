"""Rank complete vectors by agreement across prompt families and across calls.
Code by OpenAI Codex. All comparisons use official labelled data only.
"""
import json,sys,csv,math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'v16'),str(here.parent/'final')]
from evaluate import work,groups,read,signature,publish

def support(options,programs):
    # Use one vote per configuration, and average across prompts from the same model.
    family={'qwen3':'third','qwen0':'qwen'}
    votes={}
    for name,items in programs.items():
        if not items:continue
        model=family.get(name,name.split('/')[0])
        votes.setdefault(model,[]).append([signature(i['outputs']) for i in items if i['outputs']])
    keys=[signature(o['outputs']) for o in options]
    varying=[i for i in range(len(keys[0])) if len({k[i] for k in keys})>1]
    def average(a):return sum(a)/len(a) if a else 0.
    for k,o in zip(keys,options):
        mass=[];sim=[];wins=[];minimum=[]
        for m,configs in votes.items():
            exact=[];partial=[];best=[];least=[]
            for c in configs:
                if not c:continue
                score=Counter(c)
                exact.append(score[k]/len(c))
                best.append(float(score[k]==max(score.values()))/sum(v==max(score.values()) for v in score.values()))
                parts=[sum(t[i]==k[i] for t in c)/len(c) for i in varying]
                partial.append(average(parts))
                least.append(min(parts,default=0.))
            mass.append(average(exact));sim.append(average(partial))
            wins.append(average(best));minimum.append(average(least))
            o['support_'+m]=average(exact)
        o['family']=average(mass)
        o['common']=sorted(mass)[len(mass)//2]
        o['calls']=average(sim)
        o['weakest']=average(minimum)
        o['prompt']=average(wins)
        o['diversity']=average([math.sqrt(x) for x in mass])
        o['strong']=max(mass)
        o['strict']=min(mass)
        o['coverage']=average([float(x>0) for x in mass])
        o['reason']=average([o.get('support_'+m,0.) for m in ('third','qwen')])
        o['coder']=o.get('support_coder',0.)

def collect():
    votes=json.loads((work/'families12.json').read_text())
    left=read(work/'replay10/runs/v10_cases.json')
    right=read(work/'replay12/runs/v12_cases.json')
    rows=[]
    for key,opts in right.items():
        if key not in left:continue
        l=groups(left[key]);r=groups(opts)
        options=[]
        for k in dict.fromkeys([*l,*r]):
            if k not in r:continue
            o=dict(r[k])
            o['outputs']=l.get(k,r[k])['outputs']
            o['j']=l.get(k,{}).get('judge',0.)
            o['ll']=o['lik_coder']
            o['base']=o['share']+o['ll']+o['j']
            options.append(o)
        support(options,votes[key])
        rows.append(dict(task_id=key,options=options))
    return rows

def methods():
    m={'V15':lambda o:o['base']}
    for s in ['family','common','calls','weakest','prompt','diversity','strong','strict','coverage','reason','coder']:
        m[s]=lambda o,s=s:o[s]+o['ll']+o['j']
        m['blend_'+s]=lambda o,s=s:.5*(o[s]+o['share'])+o['ll']+o['j']
        m['soft_'+s]=lambda o,s=s:o[s]+.5*(o['ll']+o['j'])
    return m

def check(rows,functions):
    labelled=[r['options'] for r in rows if 'ok' in r['options'][0]]
    solved=[opts for opts in labelled if any(o['ok'] for o in opts)]
    print('Labelled',len(labelled),'solvable',len(solved))
    y=np.array([next(i for i,o in enumerate(t) if o['ok']) for t in solved])
    for name,f in functions.items():
        raw=[[f(o) for o in opts] for opts in solved]
        width=max(map(len,raw))
        x=np.array([v+[-np.inf]*(width-len(v)) for v in raw])
        x=x-x[np.arange(len(y)),y,None]
        def loss(t):return logsumexp(x*t,axis=1)
        def value(t,i):
            v=loss(t)
            return v.sum()-v[i]
        ll=np.mean([loss(minimize_scalar(value,args=(i,),bounds=(.001,10),method='bounded').x)[i] for i in range(len(y))])
        hit=(x.argmax(axis=1)==y)
        if name=='V15':initial=hit
        print(f'{name:23s} {hit.sum()}  {ll:.4f}  gained {(hit&~initial).sum()} lost {(initial&~hit).sum()}')
def export(rows,method,prefix):
    with (work/'v15.csv').open() as f:base={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
    diff=0
    for r in rows:
        k=r['task_id']
        if k not in base:continue
        opts=r['options']
        assert signature(max(opts,key=lambda o:o['base'])['outputs'])==signature(base[k])
        out=max(opts,key=method)['outputs']
        diff+=signature(out)!=signature(base[k])
        base[k]=out
    print('Predictions changed',diff)
    publish(base,work/(prefix+'.csv'))
if __name__=='__main__':
    rows=collect()
    check(rows,methods())
    for name in sys.argv[1:]:export(rows,methods()[name],'v22_'+name)
