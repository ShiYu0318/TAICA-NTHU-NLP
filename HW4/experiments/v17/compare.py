"""Evaluate V17 candidate rescoring against official labels. OpenAI Codex."""
import sys,json,csv
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'v16'),str(here.parent/'final')]
from evaluate import *
def options17(source):
    ratio=read(source/'direct17_cases.json')
    initial=read(work/'replay10/runs/v10_cases.json')
    original=read(work/'result12/runs/v12_cases.json')
    assert ratio.keys()==original.keys()
    rows=[]
    for k,new in ratio.items():
        prior=groups(initial.get(k,[]));left=groups(original[k])
        ordered=groups(new)
        order=list(dict.fromkeys([*prior,*left,*ordered]))
        t=[]
        for v in order:
            if v not in left and v not in ordered:continue
            fresh=ordered.get(v,{})
            s=left.get(v,{})
            old=prior.get(v,{})
            a=dict(fresh or s)
            a['outputs']=(old or s or fresh)['outputs']
            a['original']=bool(s)
            a['j0']=old.get('judge',0.)
            a['agree']=min(a['j0'],s.get('second',0.))
            a['j1']=s.get('judge',0.)
            a['j2']=fresh.get('judge17',0.)
            a['v15']=a['share']+a['lik_coder']+a['j0'] if s else -10
            a['v18']=a['share']+.5*a['lik_coder']+a['agree'] if s else -10
            a['direct']=fresh.get('fast',0.)
            a['lik']=fresh.get('lik_direct17',a['lik_coder'])
            a['votes']=(a['direct']+a['share'])/2
            a['judgement']=(a['j1']+a['j2']+a['j0'])/(2+bool(prior))
            a['reliable']=min(a['direct'],a['j2'])
            t.append(a)
        rows.append(dict(task_id=k,options=t,paired=bool(prior)))
    return rows
rules={
 'V15':lambda o:o['v15'],
 'V18':lambda o:o['v18'],
 'direct':lambda o:o['direct'],
 'votes':lambda o:o['votes'],
 'new':lambda o:o['direct']+o['lik']+o['j2'],
 'combined':lambda o:o['votes']+o['lik']+o['judgement'],
 'robust':lambda o:o['votes']+.5*o['lik']+max(o['agree'],o['reliable']),
 'augment':lambda o:o['share']+o['j0']+o['lik']+.5*o['direct'],
 'joint':lambda o:o['share']+o['j0']+o['lik']+o['reliable'],
 'consensus':lambda o:o['votes']+.5*o['lik']+o['agree'],
}
if __name__=='__main__':
    cases=options17(work/'replay17/runs')
    labelled=[r for r in cases if 'ok'in r['options'][0]]
    print('labelled',len(labelled),'solvable',sum(any(o['ok'] for o in r['options']) for r in labelled))
    evaluate(labelled,rules)
    if len(sys.argv)>1:
        key=sys.argv[1]
        with (work/'v15.csv').open() as f:out={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
        diff=0
        for r in cases:
            k=r['task_id']
            if k not in out or (key=='V15' and not r['paired']):continue
            best=max(r['options'],key=rules[key])['outputs']
            diff+=signature(best)!=signature(out[k])
            out[k]=best
        print(diff,'new choices')
        publish(out,work/f'v17_{key}.csv')
