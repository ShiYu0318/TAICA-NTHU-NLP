"""Regularized within-task ranking. Report leave-one-task-out results for the final coefficients.
OpenAI Codex. Prompt weights are fixed prior to fitting so this is not a full holdout.
"""
import balance as b
from balance import *
from scipy.optimize import minimize
from scipy.special import softmax

def fit(features,reg,prior):
    # Listwise logistic loss, ridge shrinkage around a pre-specified rule.
    width=max(len(x) for x,y in features)
    data=np.zeros((len(features),width,len(prior)))
    mask=np.zeros((len(features),width),dtype=bool)
    for i,(x,y) in enumerate(features):
        data[i,:len(x)]=x-x[y];mask[i,:len(x)]=True
    def loss(w):
        a=np.where(mask,data@w,-np.inf)
        norm=logsumexp(a,axis=1)
        deriv=(np.exp(a-norm[:,None])[:,:,None]*data).sum(axis=(0,1))
        d=w-prior
        return norm.sum()+.5*reg*d@d,deriv+reg*d
    result=minimize(loss,prior,jac=True,bounds=[(0,None)]*len(prior),method='L-BFGS-B')
    assert result.success,result.message
    return result.x

def attach(rows,version):
    sys.path.insert(0,str(here.parent/'v17'))
    import compare
    new=compare.options17(work/f'replay{version}/runs')
    verify={r['task_id']:groups(r['options']) for r in new}
    for r in rows:
        for o in r['options']:
            f=verify[r['task_id']][signature(o['outputs'])]
            o.update(direct=f['direct'],late=f['j2'],j1=f['j1'],agree=f['agree'])
            o['all_judges']=np.mean([o['j'],o['j1'],o['late']])
            o['assurance']=min(o['late'],o['direct'])
            o['second']=f['second']
def test(rows,features,prior,reg):
    def feat(o):return np.asarray([o[f] for f in features.split()])
    known=[r['options'] for r in rows if any(o.get('ok') for o in r['options'])]
    xy=[(np.stack([feat(o) for o in opts]),next(i for i,o in enumerate(opts) if o['ok'])) for opts in known]
    same=[max(t,key=lambda o:o['base'])['ok'] for t in known]
    ll=[];correct=[]
    for i,(x,y) in enumerate(xy):
        w=fit(xy[:i]+xy[i+1:],reg,np.array(prior,float))
        scores=x@w
        ll.append(logsumexp(scores)-scores[y])
        correct.append(scores.argmax()==y)
    w=fit(xy,reg,np.array(prior,float))
    win=sum(c and not s for c,s in zip(correct,same));lose=sum(s and not c for c,s in zip(correct,same))
    print(f"{sum(correct)}  {np.mean(ll):.4f}  +{win} -{lose}  {w.round(2)}")
    return lambda o:feat(o)@w
if __name__=='__main__':
    rows=collect()
    attach(rows,sys.argv[1])
    for k,features in enumerate(['share j ll','share j ll family calls prompt reason coder',
                                 'share j ll second direct late','share j ll agree assurance direct calls family',
                                 'share j ll all_judges direct family strict coverage',
                                 'share j ll j1 direct second reason coder late calls']):
        print(k,features)
        for mode,(prior,reg) in enumerate([([0,0,0],.75),([2,2,2],1),([2,2,2],3)]):
            prior=prior+[0.]*(len(features.split())-3)
            method=test(rows,features,prior,reg)
            if str(k)+'_'+str(mode) in sys.argv[2:]:
                export(rows,method,f'fit{sys.argv[1]}_{k}_{mode}')
