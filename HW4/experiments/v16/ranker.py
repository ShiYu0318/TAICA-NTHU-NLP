"""Compare regularized conditional-choice fits by held-out task. OpenAI Codex."""
from evaluate import *
from scipy.optimize import minimize
from scipy.special import logsumexp
def matrices(cases,signals):
    return [(np.array([[o[f] for f in signals] for o in r['options']]),np.array([o.get('ok',False) for o in r['options']])) for r in cases]
def fit17(data,prior,penalty=.35):
    def loss(w):
        val=penalty*((w-prior)@(w-prior))/2; grad=penalty*(w-prior)
        for x,y in data:
            if not y.any():continue
            z=x@w
            z-=z.max()
            p=np.exp(z);p/=p.sum()
            val-=math.log(max(1e-300,p[y].sum()))
            grad+=x.T@(p-y*p/max(1e-300,p[y].sum()))
        return val,grad
    return minimize(loss,prior.copy(),jac=True,bounds=[(0,None)]*len(prior)).x
def oof(data,prior):
    hits=0;loss=[]
    for i,(x,y) in enumerate(data):
        z=x@fit17(data[:i]+data[i+1:],prior)
        hits+=y[np.argmax(z)]
        if y.any():loss.append(logsumexp(z)-logsumexp(z[y]))
    return hits,round(np.mean(loss),3)
def main():
    seq=collect('both')
    known=[r for r in seq if 'ok'in r['options'][0]]
    candidates={
      'old':dict(share=1,j0=1,lik=1),
      'mix':dict(share=1,j0=1,j1=1,lik=1),
      'rev':dict(share=1,j0=1,j1=.5,j2=.5,lik2=1,gen=.5),
      'reviews':dict(share=1,j0=1,j1=1,j2=1),
      'unified':dict(share=1,avg=1,lik2=1,gen=.5),
      'quality':dict(share=1,j0=1,j2=.5,lik=1,gen=.5),
      'zero':dict(share=0,j0=0,j1=0,j2=0,gen=0,lik=0,lik2=0)}
    out=Path(__file__).resolve().parents[2]/'runs/resume'
    for key,cfg in candidates.items():
        data=matrices(known,cfg);prior=np.array(list(cfg.values()),float)
        w=fit17(data,prior)
        with (out/'v15.csv').open() as f: preds={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
        diff=0
        for r in seq:
            if r['task_id'] not in preds:continue
            x=matrices([r],cfg)[0][0];winner=r['options'][np.argmax(x@w)]
            diff+=signature(preds[r['task_id']])!=signature(winner['outputs'])
            preds[r['task_id']]=winner['outputs']
        print(key,oof(data,prior),w.round(2),diff,flush=True)
        if len(sys.argv)>1 and sys.argv[1]==key:publish(preds,out/('v16_'+key+'.csv'))
if __name__=='__main__':main()
