"""Check prompt order independently, evaluate Coder-Reviewer signals on labelled tasks.
Forward and reverse scoring adapted from https://arxiv.org/abs/2211.16490 .
OpenAI Codex. No tuning on hidden tasks.
"""
from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'v22'),str(here.parent/'final')]
from balance import *
from bidirectional import compute
from scipy.special import softmax

def signals(pairs):
    """Each row contains total token log probability and token count."""
    def clip(x,scale):return np.maximum(-1.,(x-x.max())/scale)
    values={}
    for key,vector in pairs.items():
        ll,n=np.array(vector,float).T
        assert np.all(np.isfinite(ll)) and np.all(n>0)
        values[key]=clip(ll,6.)
        values[key+'_norm']=clip(ll/n,.25)
        values[key+'_prob']=softmax(ll/3.)
        values[key+'_mean']=ll/n
    if 'reviewer' in pairs and 'coder' in pairs:
        total=values['reviewer_mean']+values['coder_mean']
        values['bidi']=clip(total,.4)
        values['bidi_prob']=softmax(total*6.)
        values['review_norm']=.5*(values['reviewer']+values['coder_norm'])
        if 'comment' in pairs:
            values['both']=.5*(values['reviewer']+values['comment'])
            values['mean_three']=(values['reviewer']+values['comment']+values['coder_norm'])/3
    return values

def enrich(rows,source):
    root=work/'result24/runs'
    all_modes=[s for s in ('reviewer','coder','comment') if (root/f'bidi_{s}.json').exists()]
    assert all_modes
    data=compute(source,root,all_modes)
    opts_by_key={c['task_id']:c['options'] for c in source}
    for r in rows:
        k=r['task_id']
        index={signature(o['outputs']):i for i,o in enumerate(opts_by_key[k])}
        z=signals({name:table[k] for name,table in data.items()})
        for o in r['options']:
            i=index[signature(o['outputs'])]
            o.update({'cr_'+n:float(value[i]) for n,value in z.items()})
    methods={'V15':lambda o:o['base']}
    for key in z:
        if key.endswith('_mean'):continue
        s='cr_'+key
        methods['only_'+key]=lambda o,s=s:o[s]
        methods['add_'+key]=lambda o,s=s:o['base']+.5*o[s]
        methods['joint_'+key]=lambda o,s=s:o['share']+o['j']+.5*(o[s]+o['ll'])
        methods['verify_'+key]=lambda o,s=s:o['share']+.5*(o['ll']+o['j'])+o[s]
    return methods
if __name__=='__main__':
    source=json.loads((work/'replay12/runs/v12_cases.json').read_text())
    rows=collect()
    methods=enrich(rows,source)
    check(rows,methods)
    for name in sys.argv[1:]:export(rows,methods[name],'v24_'+name)
