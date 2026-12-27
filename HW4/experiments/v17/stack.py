"""Evaluate V17 or V21 with agreement across independently prompted configurations.
Labels are never passed in model prompts. OpenAI Codex.
"""
from compare import *
sys.path.insert(0,str(here.parent/'v18'))
sys.path.insert(0,str(here.parent/'v20'))
from reliability import set_features
from eval20 import scores

def enrich17(rows):
    set_features(rows,work/'result12/runs')
    order=read(work/'replay12/runs/v12_cases.json')
    for r in rows:
        part='label' if 'ok' in r['options'][0] else 'test'
        key=r['task_id']
        ll=scores(key,part,None,'doc')['ll']
        index={signature(o['outputs']):i for i,o in enumerate(order[key])}
        for o in r['options']:
            v=signature(o['outputs'])
            o['doc']=ll[index[v]] if v in index else o['lik']
            o['v15']=o['share']+o['j0']+o['lik_coder'] if o['original'] else -10
            o['prior']=(o['lik_coder']+o['doc'])/2
            o['vm']=.65*o['share']+.35*o['direct']
            o['ja']=.5*o['j0']+.25*o['j2']+.25*o['second']
            o['assured']=min(o['second'],.5*(o['j0']+o['j2']))
            o['direct_support']=min(o['direct'],o['j2'])
            o['meanlik']=.5*(o['lik']+o['prior'])
            o['agreement']=max(o['agree'],o['direct_support'])
            o['pooled']=np.mean([o['j0'],o['second'],o['j2']])
            o['first']=o['share']+o['lik_coder']+o['j0']
            o['soft']=o['vm']+.5*o['meanlik']
            o['strict']=o['vm']+o['meanlik']

def choices():
    return {
        'V15':lambda o:o['v15'],
        'V18':lambda o:o['v18'],
        'reviewed':lambda o:o['soft']+o['assured'],
        'diverse':lambda o:o['strict']+o['ja'],
        'hybrid':lambda o:o['soft']+o['agreement'],
        'two_votes':lambda o:o['vm']+o['agree']+.5*o['lik_coder'],
        'verified':lambda o:o['strict']+o['j0']+.5*o['direct_support'],
        'review':lambda o:o['first']+.5*o['direct_support'],
        'prior':lambda o:o['vm']+o['prior']+o['j0'],
        'second':lambda o:o['strict']+o['second'],
        'mixture':lambda o:o['strict']+o['pooled'],
        'correction':lambda o:o['soft']+o['direct_support']+o['agree'],
    }

def export(rows,method,name):
    with (work/'v15.csv').open() as f:preds={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
    diff=0
    for r in rows:
        k=r['task_id']
        if k not in preds:continue
        best=max(r['options'],key=method)['outputs']
        diff+=signature(preds[k])!=signature(best)
        preds[k]=best
    print(name,diff,'changed')
    publish(preds,work/(name+'.csv'))

if __name__=='__main__':
    version=sys.argv[1]
    rows=options17(work/f'replay{version}/runs')
    enrich17(rows)
    known=[r for r in rows if 'ok' in r['options'][0]]
    evaluate(known,choices())
    for name in sys.argv[2:]:export(rows,choices()[name],'stack'+version+'_'+name)
