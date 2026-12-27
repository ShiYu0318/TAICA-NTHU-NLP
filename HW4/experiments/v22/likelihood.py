"""Compare fixed robust pooling rules on individual Coder assertion scores. OpenAI Codex."""
from balance import *
from scipy.special import softmax

def transforms(ll,opts,indices):
    assert np.allclose(ll.sum(0),[o['lik_coder_raw'] for o in opts])
    lengths=np.array([[len(repr(o['outputs'][i])) for o in opts] for i in indices])
    def deficit(x):return x-x.max(-1,keepdims=True)
    def clip(x):return np.maximum(deficit(x)/6,-1.)
    raw=ll.sum(0)
    dif=deficit(ll)
    z=deficit(raw)
    ll_short=ll/(lengths**.5)
    power=ll/(lengths**.25)
    result={'clipped':clip(raw),'per_call':clip(ll).mean(0),'per_sum':clip(clip(ll).sum(0)*6),
            'sqrt':clip(ll_short.sum(0)*2),'quarter':clip(power.sum(0)*1.5),
            'decay':np.expm1(z/6),'logistic':np.tanh(z/6),'log':-np.log1p(-z/6),
            'bounded':np.maximum(z/6,-2.),'soft':clip(.5*raw),
            'plurality':softmax(ll,axis=1).mean(0),'joint':softmax(raw/2),
            'range':np.mean(dif/np.maximum(-dif.min(1,keepdims=True),2.),axis=0),
            'worst':clip(dif.min(0)),'best':clip(dif.max(0)),'median':clip(np.median(dif,axis=0)*2),
            'sign':np.mean(dif==0,axis=0),'delta':clip((ll+.3*lengths).sum(0)),
            'long':clip((ll-.3*lengths).sum(0))}
    return result

def setup(rows):
    path=work/'replay12/runs'
    src=iter(json.loads((path/'v12_likelihood_coder.json').read_text())['total'])
    rmap={r['task_id']:groups(r['options']) for r in rows}
    for k,opts in read(path/'v12_cases.json').items():
        calls=[i for i in range(len(opts[0]['outputs'])) if len({repr(signature(o['outputs'][i])) for o in opts})>1][:3]
        ll=np.array([[next(src) for o in opts] for i in calls])
        if k not in rmap:continue
        values=transforms(ll,opts,calls)
        for j,o in enumerate(opts):
            a=rmap[k][signature(o['outputs'])]
            for name,t in values.items():a[name]=float(t[j])
    assert next(src,None) is None
    methods={'V15':lambda o:o['base']}
    for name in values:
        methods[name]=lambda o,n=name:o['share']+o['j']+o[n]
        methods['mix_'+name]=lambda o,n=name:o['share']+o['j']+.5*(o[n]+o['ll'])
    return methods

if __name__=='__main__':
    rows=collect()
    scores=setup(rows)
    check(rows,scores)
    for name in sys.argv[1:]:export(rows,scores[name],'v22_'+name)
