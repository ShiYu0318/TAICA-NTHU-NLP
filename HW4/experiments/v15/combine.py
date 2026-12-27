"""Compare evidence across three-model sampling runs on shared labelled disputes.
Uses no test references or task-specific decisions. Written by OpenAI Codex.
"""
from pathlib import Path
from collections import Counter
import sys,json
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'experiments/final'))
from validation import evaluate
from lib import signature

def combine(a,b):
    # Missing options receive no vote and a likelihood floor. A missing judge vote is neutral.
    by={}
    # V12 converts non-JSON reference values such as match objects to booleans.
    # Use a single label definition across both candidate pools.
    gold={signature(o["outputs"]) for o in b if o.get("ok")}
    if not gold: gold={signature(o["outputs"]) for o in a if o.get("ok")}
    assert len(gold)<=1
    for source,items in [('a',a),('b',b)]:
        for o in items:
            key=signature(o['outputs'])
            r=by.setdefault(key,dict(outputs=o['outputs'],a=0.,b=0.,j=0.,x=-1.,y=-1.,qa=0.,qb=0.,ca=0.,t=0.))
            if 'ok'in o:
                r['ok']=key in gold
            if source=='a':r.update(a=o['share'],j=o['judge'],x=o['coder'],qa=o['qwen'])
            else:r.update(b=o['share'],y=o['lik_coder'],qb=o['share_qwen'],ca=o['share_coder'],t=o['share_third'])
    for o in by.values():
        o['p']=(o['a']+o['b'])/2
        o['lk']=max(o['x'],o['y'])
        o['reason']=(o['qb']+o['t'])/2
    return list(by.values())

def paired(only_labels=True):
    def get(v):
        path=base/f'runs/resume/replay{v}/runs/v{v}_cases.json'
        return {r['task_id']:r['options'] for r in json.loads(path.read_text()) if ('ok' in r['options'][0])==only_labels}
    a,b=get(10),get(12)
    return [dict(task_id=k,options=combine(v,b[k])) for k,v in a.items() if k in b]

def report():
    cases=paired()
    rules=dict(first=lambda o:o['a']+o['j']+o['x'],
               v10_fit=lambda o:1.43*o['a']+1.56*o['j']+1.67*o['x'],
               v12_nojudge=lambda o:o['b']+o['y'],
               judge=lambda o:o['j']+.15*o['a'],
               merged=lambda o:o['p']+o['j']+o['lk'],
               focus=lambda o:o['b']+o['j']+o['y'],
               reason=lambda o:o['reason']+o['j']+o['lk'],
               coder=lambda o:o['ca']+o['j']+o['lk'],
               balanced=lambda o:o['reason']+o['j']+.5*o['ca']+.5*o['lk'],
               second=lambda o:o['t']+o['j']+o['lk'],
               qwen=lambda o:o['qb']+o['j']+o['lk'])
    print('Labelled coverage',sum(any(o['ok'] for o in r['options']) for r in cases),len(cases))
    evaluate(cases,rules)
if __name__=='__main__':report()
