"""Join model outputs within a problem, then compare decision rules ONLY on labelled data.
Codex, reusing Claude's prompt and execution code. Run from HW4.
"""
import sys, json, argparse, csv, math
from pathlib import Path
from collections import Counter
import numpy as np
base=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(base/'experiments/final'))
from validation import evaluate
from lib import signature,ids,publish
work=base/'runs/resume'
def read(file):
    return {r['task_id']:r['options'] for r in json.loads(file.read_text())}
def groups(opts):
    return {signature(o['outputs']):o for o in opts}
def join(initial,full,revisions,old):
    new=groups(revisions or initial)
    original=groups(initial)
    prev=groups(old)
    later=groups(full)
    values={}
    for k in [*prev,*original,*new]:
        if k in values or (k not in new and k not in original):continue
        v=original.get(k,{})
        before=prev.get(k,{})
        after=later.get(k,{})
        rev=new.get(k,{})
        rep=before or v or rev
        item=dict(outputs=rep['outputs'],share=v.get('share',0.),lik=v.get('lik_coder',-1.),
                  j0=before.get('judge',0.),j1=after.get('judge',0.),j2=rev.get('review',0.),
                  gen=rev.get('revision',0.),member=bool(v),original=bool(prev),expanded=bool(rev),
                  lik2=rev.get('lik_rev16',v.get('lik_coder',-1.)))
        if 'ok' in (v or rev):item['ok']=(v or rev)['ok']
        judge_votes=[item['j0']] if prev else []
        if after or later:judge_votes.append(item['j1'])
        if any('review' in a for a in new.values()):judge_votes.append(item['j2'])
        item['avg']=float(np.mean(judge_votes)) if judge_votes else 0.
        values[k]=item
    return list(values.values())

def collect(version):
    root=work/'replay12/runs'
    first=read(root/'v12_cases.json')
    old=read(work/'replay10/runs/v10_cases.json')
    full=read(work/'result12/runs/v12_cases.json') if version in ('12','both') else {}
    rev=read(work/'result16/runs/rev16_cases.json') if version in ('16','both') else {}
    for dataset in (full,rev):
        if dataset:assert set(dataset)==set(first)
    if full:
        for k,t in full.items():
            assert list(groups(t))==list(groups(first[k]))
            assert all('judge' in o for o in t)
    return [dict(task_id=k,paired=k in old,options=join(vals,full.get(k,[]),rev.get(k,[]),old.get(k,[]))) for k,vals in first.items()]

def rules(version):
    out={'V15':lambda o:o['share']+o['j0']+o['lik'] if o['member'] else -10,
         'vote':lambda o:o['share'],
         'blend':lambda o:o['share']+o['avg']+o['lik'],
         'blend_judge':lambda o:o['share']+2*o['avg']+o['lik']}
    if version in ('12','both'):
        out.update(new=lambda o:o['share']+o['j1']+o['lik'],
                   judge=lambda o:o['j1']+.1*o['share'])
    if version in ('16','both'):
        out.update(revise=lambda o:o['share']+o['avg']+o['lik2']+o['gen'],
                   correction=lambda o:o['share']+o['j2']+o['lik2']+o['gen'],
                   consensus=lambda o:o['share']+2*o['avg']+o['lik2']+.5*o['gen'],
                   novel=lambda o:o['share']+o['avg']+o['lik2']+.5*o['gen'])
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('version',choices=['dry','12','16','both'])
    p.add_argument('--write',help='After validation, export one decision rule to a CSV. No network submission.')
    a=p.parse_args()
    cases=collect(a.version)
    known=[r for r in cases if 'ok' in r['options'][0]]
    print('correct option available',sum(any(o['ok'] for o in r['options']) for r in known),'/',len(known))
    paired=[r for r in known if r['paired']]
    options=rules(a.version)
    evaluate(paired,options)
    print('All labelled conflicts, including those absent from V10')
    evaluate(known,options)
    if a.write:
        score=options[a.write]
        with (work/'v15.csv').open() as f: final={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
        changes=0
        for r in cases:
            k=r['task_id']
            if k not in final or (a.write=='V15' and not r['paired']):continue
            pred=max(r['options'],key=score)['outputs']
            changes+=signature(final[k])!=signature(pred)
            final[k]=pred
        print('New decisions',changes)
        publish(final,work/f"candidate_{a.version}_{a.write}.csv")
if __name__=='__main__':main()
