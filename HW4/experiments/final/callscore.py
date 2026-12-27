"""Compare bounded per-call evidence and per-program likelihood. Claude original samples, Codex analysis."""
import numpy as np
import json
from pathlib import Path
from validation import evaluate,root
from math import log
def features(path,prefix='v10',models=('coder','qwen')):
    cases=json.loads((path/(prefix+'_cases.json')).read_text())
    for m in models:
        ll=json.loads((path/(prefix+'_likelihood_'+m+'.json')).read_text())['total']
        start=0
        for r in cases:
            opts=r['options']
            nd=sum(len({repr(x) for x in group})>1 for group in zip(*(o['outputs'] for o in opts)))
            raw=m+'_raw' if prefix=='v10' else 'lik_'+m+'_raw'
            for n in range(min(nd,3),0,-1):
                a=np.array(ll[start:start+len(opts)*n]).reshape(n,-1)
                if np.allclose(a.sum(axis=0),[o[raw] for o in opts]):break
            else:raise ValueError("likelihood grouping mismatch")
            start+=n*len(opts)
            a-=a.max(axis=1,keepdims=True)
            for j,o in enumerate(opts):
                o['call_'+m]=np.maximum(a[:,j]/3,-1).mean()
                o['pref_'+m]=np.exp(a[:,j]).mean()
                o['avg_'+m]=max(-1,a[:,j].mean()/6)
                o['wins_'+m]=(a[:,j]==0).mean()
    assert start==len(ll)
    return cases
if __name__=='__main__':
    L=[r for r in features(root/'runs/resume/orig10/runs') if 'ok' in r['options'][0]]
    metrics=('call_coder','pref_coder','avg_coder','wins_coder','call_qwen','pref_qwen','avg_qwen','wins_qwen')
    evaluate(L,{k:lambda o,k=k:o['share']+o['judge']+o[k] for k in metrics})
