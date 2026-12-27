"""Execution overlap (SRank) and generated checks (CodeT), adapted to fixed output groups.
https://arxiv.org/abs/2311.03366 and https://arxiv.org/abs/2207.10397
OpenAI Codex. No access to hidden reference solutions.
"""
from tester import *
import numpy as np
sys.path.insert(0,str(here.parent/'v22'))
from balance import check,export
def enrich_group(opts,matrix):
    outputs=[signature(o['outputs']) for o in opts]
    overlap=np.array([[sum(a==b for a,b in zip(i,j))/len(i) for j in outputs] for i in outputs])
    agree=np.array(matrix,float)
    mass=np.array([.75*o['share']+.25*o['direct'] for o in opts])
    raw=np.array([o['share'] for o in opts])
    passrate=agree.mean(1) if agree.shape[1] else np.zeros(len(opts))
    yes=mass@agree
    good=agree[:,(yes>0)&(yes<.999*mass.sum())]
    useful=good.mean(1) if good.shape[1] else np.zeros(len(opts))
    weights=np.sqrt(yes)
    conf=agree@weights/max(1e-9,weights.sum())
    signature_mass=np.array([sum(m for t,m in zip(agree,mass) if (t==p).all()) for p in agree])
    features=dict(overlap=overlap@raw, passrate=passrate, useful=useful,
                  dual=passrate*np.sqrt(signature_mass), confidence=conf,
                  srank=overlap@(mass*(.5+.5*passrate)),
                  joint=overlap@(mass+.5*passrate/max(len(opts),1)),
                  codet=passrate*np.sqrt(mass),supported=conf*np.sqrt(mass))
    for i,o in enumerate(opts):
        o.update({k:v[i] for k,v in features.items()})
        o['base']=o['v15']
        o['rest']=o['j0']+o['lik']
        o['reliablejudge']=min(o['j0'],o.get('second',0.))
        o['three']=.5*o['j0']+.25*(o['j2']+o.get('second',0.))
        o['mass']=mass[i]
    return features
def methods(features):
    m={'V15':lambda o:o['base'],'updated':lambda o:o['share']+o['rest']}
    for s in features:
        m[s]=lambda o,s=s:o[s]
        m['replace_'+s]=lambda o,s=s:o[s]+o['rest']
        m['add_'+s]=lambda o,s=s:o['share']+o['rest']+.5*o[s]
        m['cross_'+s]=lambda o,s=s:o['mass']+o['three']+.5*o['lik']+.5*o[s]
        m['agree_'+s]=lambda o,s=s:o['share']+o['reliablejudge']+.5*o['lik']+.5*o[s]
    return m
def load(v,part):
    rows=options17(work/f'replay{v}/runs')
    tests=json.loads((work/f'checks_{part}_{v}.json').read_text())
    rows=[r for r in rows if r['task_id'] in tests and r['paired']]
    for r in rows:
        features=enrich_group(r['options'],tests[r['task_id']])
    return rows,methods(features)
if __name__=='__main__':
    v=sys.argv[1]
    rows,m=load(v,'label')
    check(rows,m)
    if len(sys.argv)>2:
        tasks,_=load(v,'test')
        for name in sys.argv[2:]:export(tasks,m[name],f'cross{v}_{name}')
