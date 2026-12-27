"""Evaluate evidence on labelled rows without using Kaggle scores. OpenAI Codex."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import softmax
root=Path(__file__).resolve().parents[2]
work=root/'runs/resume'
sys.path.insert(0,str(root/'experiments/final'))
from validation import evaluate

def features(cases,views):
    for r in cases:
        opts=r['options']
        for kind,data in views.items():
            a=np.asarray(data[r['task_id']])
            assert a.shape==(len(opts),len(opts))
            centered=a.mean(axis=0)
            for i,o in enumerate(opts):
                o[kind]=softmax(centered)[i]
                o[kind+'_p']=softmax(a,axis=1).mean(axis=0)[i]
                o[kind+'_z']=np.clip((centered[i]-centered.max())/4,-1,0)
        for o in opts:
            o['mean']=np.mean([o[k] for k in views])
            o['base']=o['share']+o['judge']+o['coder']
            o['judged']=o['judge']+.15*o['share']

def validation():
    rows=json.loads((work/'replay10/runs/v10_cases.json').read_text())
    L=[r for r in rows if 'ok' in r['options'][0]]
    views={f.stem[6:]:d for f in sorted((work/'v14').glob('label_*.json')) if len(d:=json.loads(f.read_text()))==len(L) and all(len(d[r['task_id']])==len(r['options']) for r in L)}
    if not views: return print("No complete label view yet.")
    features(L,views)
    names=['base','judged',*views,'mean']
    rules={n:lambda o,n=n:o[n] for n in names}
    for k in [*views,'mean']:
        rules['equal+'+k]=lambda o,k=k:o['base']+o[k]
        rules['judge+'+k]=lambda o,k=k:o['judged']+o[k]
    evaluate(L,rules)
if __name__=='__main__':validation()
