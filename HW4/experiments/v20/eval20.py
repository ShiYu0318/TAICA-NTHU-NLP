"""Evaluate scoring templates on labelled disagreements and export only after explicit selection."""
import sys,json,csv
from pathlib import Path
import numpy as np
from scipy.special import softmax
root=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(root/'experiments/v16'),str(root/'experiments/final')]
from evaluate import *
import functools
@functools.lru_cache(maxsize=24)
def load_nll(path):return json.loads(path.read_text())
def scores(key,split,data,mode):
    source=load_nll(work/f'v20/{split}_{mode}.json')
    if key not in source:return
    values=np.asarray(source[key])
    total,length,first=values[:,:,0],values[:,:,1],values[:,:,2]
    def support(cost):return np.clip((cost.min()-cost)/6,-1.,0)
    out={'ll':support(total.sum(0)),'short':support((total/(length**.5)).sum(0)*2),
         'p':softmax(-total,axis=1).mean(0),'head':support(first.sum(0))}
    return out

def enrich(known,split,modes):
    order=read(work/'replay12/runs/v12_cases.json')
    for r in known:
        k=r['task_id']
        index={signature(o['outputs']):j for j,o in enumerate(order[k])}
        for mode in modes:
            features=scores(k,split,r,mode)
            if features is None:raise KeyError(mode)
            for o in r['options']:
                for f,v in features.items():o[mode+'_'+f]=v[index[signature(o['outputs'])]]
        for o in r['options']:
            o['judge']=o['j0']
            o['rest']=o['share']+o['judge']
            o['base']=o['rest']+o['lik']
def main():
    cases=collect('12')
    known=[r for r in cases if 'ok' in r['options'][0]]
    modes=[p.stem[6:] for p in sorted((work/'v20').glob('label_*.json')) if len(json.loads(p.read_text()))==len(known)]
    print('complete',modes)
    if not modes:return
    enrich(known,'label',modes)
    rules={'V15 on all':lambda o:o['base']}
    for mode in modes:
        for f in ['ll','short','p']:
            key=mode+'_'+f
            rules[key]=lambda o,key=key:o['rest']+o[key]
            rules['avg_'+key]=lambda o,key=key:o['rest']+.5*(o['lik']+o[key])
    evaluate(known,rules)
if __name__=='__main__':main()
