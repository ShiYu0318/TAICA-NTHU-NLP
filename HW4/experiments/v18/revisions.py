"""Compare conservative support from revision proposals, on labelled problems only."""
from reliability import *
def signals():
    cases=collect('both')
    set_features(cases,work/'result12/runs')
    for r in cases:
        opts=r['options']
        for o in opts:
            # Require agreement between two independently prompted systems.
            o['support']=min(o['gen'],o['j2'])
            o['updated']=o['share']+.5*o['lik2']+o['unanimity']
            o['regular']=o['share']+o['j0']+o['lik2']
            o['stable']=max(o['unanimity'],o['support'])
            o['intersect']=min(o['j0'],max(o['gen'],o['second']))
            o['independent']=min(o['second'],max(o['gen'],o['j0']))
            o['new_vote']=.5*(o['j2']+o['gen'])
    return cases

rules={
 'three-model':lambda o:o['weak']+o['unanimity'],
 'agreed':lambda o:o['updated']+.5*o['support'],
 'dual':lambda o:o['weak']+o['stable'],
 'review':lambda o:o['share']+o['lik2']+o['stable'],
 'overlap':lambda o:o['weak']+o['intersect'],
 'independent':lambda o:o['weak']+o['independent'],
 'new_pool':lambda o:o['regular']+.5*o['support'],
 'conservative':lambda o:o['v15']+.5*o['support'],
 'corroborate':lambda o:o['weak']+o['unanimity']+.5*o['support'],
 'avg':lambda o:o['weak']+.5*(o['new_vote']+o['cross']),
 'confirm':lambda o:o['regular']+.5*o['gen'],
 'alt':lambda o:o['regular']+.5*o['new_vote'],
 'baseline':lambda o:o['v15'] if o['member'] else -10
}
if __name__=='__main__':
    cases=signals()
    known=[r for r in cases if 'ok' in r['options'][0]]
    evaluate(known,rules)
    if len(sys.argv)>1:
        key=sys.argv[1]
        with (work/'v15.csv').open() as f:preds={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
        diff=0
        for r in cases:
            k=r['task_id']
            if k not in preds:continue
            best=max(r['options'],key=rules[key])['outputs']
            diff+=signature(preds[k])!=signature(best)
            preds[k]=best
        print('changed:',diff)
        publish(preds,work/('v19_'+key+'.csv'))
