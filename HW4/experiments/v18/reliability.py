"""Prefer short confident decisions and agreement across reasoning models.
OpenAI Codex. The only length feature comes from model responses.
"""
import json,re,random,sys,csv
from pathlib import Path
base=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(base/'experiments/final'),str(base/'experiments/v16')]
from evaluate import *
def pool(group,root):
    table=read(root/'v12_cases.json')
    scores={k:[0.]*len(opts) for k,opts in table.items()}
    raw={k:[0.]*len(opts) for k,opts in table.items()}
    paths=sorted(root.glob('v12_'+group+'_[0-9].json'))
    for f in paths:
        seed=int(f.stem.split('_')[-1])
        texts=json.loads(f.read_text())['texts']
        for (k,t),text in zip(table.items(),texts,strict=True):
            order=list(range(len(t)))
            random.Random(f"{k}-{seed}-{group}").shuffle(order)
            decision=re.findall(r"Answer:[\s*]*([A-F])\b",text.split("</think>")[-1])
            if decision and (idx:=ord(decision[-1])-65)<len(order):
                n=len(text.split('</think>')[0])
                scores[k][order[idx]]+=1/(1+(n/9000)**2)
                raw[k][order[idx]]+=1
    result={}
    for k,opts in table.items():
        assert np.allclose(np.array(raw[k])/len(paths),[o[group] for o in opts])
        result[k]={signature(o['outputs']):(v/len(paths),o[group]) for o,v in zip(opts,scores[k])}
    return result
def set_features(cases,root):
    for name in ['author','wording','second']:
        d=pool(name,root)
        for r in cases:
            for o in r['options']:
                o['short_'+name],o[name]=d[r['task_id']].get(signature(o['outputs']),(0.,0.))
    for r in cases:
        for o in r['options']:
            o['fast']=(o['short_wording']+o['short_author']+o['short_second'])/3
            o['cross']=(o['second']+o['j0'])/2 if r['paired'] else o['second']
            o['clean']=(o['short_second']+o['short_wording'])/2
            o['early']=.5*o['j0']+o['clean']
            o['unanimity']=min(o['j0'],o['second'])
            o['v15']=o['share']+o['lik']+o['j0']
            o['equal']=o['share']+o['lik']
            o['weak']=o['share']+.5*o['lik']
def main():
    cases=collect('12')
    set_features(cases,work/'result12/runs')
    known=[r for r in cases if 'ok' in r['options'][0]]
    rules={'v15':lambda o:o['v15']}
    for n in ['early','fast','cross','second','author','wording','clean','unanimity']:
        rules[n]=lambda o,n=n:o['equal']+o[n]
        rules[n+' soft']=lambda o,n=n:o['weak']+o[n]
    evaluate(known,rules)
    if len(sys.argv)>1:
        key=sys.argv[1]
        with (work/'v15.csv').open() as f:preds={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
        diff=0
        for r in cases:
            k=r['task_id']
            if k not in preds: continue
            best=max(r['options'],key=rules[key])['outputs']
            diff+=signature(preds[k])!=signature(best)
            preds[k]=best
        print('changed:',diff)
        publish(preds,work/('v18_'+key.replace(' ','_')+'.csv'))
if __name__=='__main__':main()
