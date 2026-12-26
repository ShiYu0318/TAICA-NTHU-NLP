"""Evaluate decision rules using only tasks with official train/dev labels. Codex."""
from pathlib import Path
import json, numpy as np
from scipy.special import softmax
from scipy.optimize import minimize_scalar
root=Path(__file__).resolve().parents[2]
def labelled(path):
    return [r for r in json.loads(path.read_text()) if 'ok' in r['options'][0]]
def evaluate(cases,signals):
    for name,func in signals.items():
        correct=np.array([int(max(c['options'],key=func)['ok']) for c in cases])
        solvable=[c['options'] for c in cases if any(o['ok'] for o in c['options'])]
        scores=[np.asarray([func(o) for o in opts]) for opts in solvable]
        y=[np.array([o["ok"] for o in opts]) for opts in solvable]
        def nll(x,skip=-1):
            return -sum(np.log(softmax(x*s)[m].sum()+1e-12) for i,(s,m) in enumerate(zip(scores,y)) if i!=skip)
        logs=[]
        for i in range(len(scores)):
            x=minimize_scalar(nll,args=(i,),bounds=(0.,8.),method="bounded").x
            logs.append(-np.log(softmax(x*scores[i])[y[i]].sum()+1e-12))
        print(f"{name:22s} hits {correct.sum()}/{len(correct)}, LOO log loss {np.mean(logs):.4f}",flush=True)
if __name__=='__main__':
    L=labelled(root/'runs/resume/orig10/runs/v10_cases.json')
    cfg={'vote':(1,0,0,0),'judge':(0,1,0,0),'likelihood':(0,0,1,0),'equal':(1,1,1,0),'V10 fitted (in sample)':(1.43,1.56,1.67,0),'majority':(.5,2,0,0),'judge+lik':(0,2,1,0),'judge double':(1,2,1,0),'judge triple':(1,3,1,0),'judge+two lik':(1,2,.5,.5),'two lik':(1,1,.5,.5)}
    evaluate(L,{n:lambda o,a=a:sum(w*o[k] for w,k in zip(a,('share','judge','coder','qwen'))) for n,a in cfg.items()})
