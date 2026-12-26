"""Call-level execution consensus ablation by OpenAI Codex.
Related work: https://arxiv.org/abs/2204.11454 and https://arxiv.org/abs/2408.13745
"""
import sys,json
from pathlib import Path
import numpy as np
from collections import Counter
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'experiments/final'))
from validation import evaluate
from lib import signature

def call_scores(opts):
    weights=np.array([o["share"] for o in opts])
    norm=weights/weights.sum()
    counts=[]
    for values in zip(*(o["outputs"] for o in opts),strict=True):
        keys=list(map(signature,values))
        if len(set(keys))==1:continue
        col=Counter()
        for v,w in zip(keys,norm):col[v]+=w
        counts.append([col[k] for k in keys])
    if not counts:return
    a=np.array(counts)
    for o,v in zip(opts,a.T):
        o["arithmetic"]=np.mean(v)
        o["geometric"]=np.exp(np.log(v).mean())
        o["weakest"]=min(v)
        o["champion"]=np.mean(v>=np.max(a,axis=1))
        o["entropy"]=np.average(v,weights=np.maximum(1-a.max(axis=1),1e-5))

def report(path):
    labelled=[r for r in json.loads(path.read_text()) if 'ok' in r['options'][0]]
    for r in labelled:call_scores(r['options'])
    names=['share','arithmetic','geometric','weakest','champion','entropy']
    if 'judge' in labelled[0]['options'][0]:
        evaluate(labelled,{k:lambda o,k=k:o[k]+o['judge']+o['coder'] for k in names})
    else:
        evaluate(labelled,{k:lambda o,k=k:o[k]+o['lik_coder'] for k in names})
if __name__=="__main__":
    for p in ['orig10/runs/v10_cases.json','smoke/runs/v12_cases.json']:
        print(p);report(base/'runs/resume'/p)
