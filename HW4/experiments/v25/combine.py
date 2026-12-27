"""Integrate extra prompts with the agreement and reverse scores from V24.
OpenAI Codex. Compare on labelled rows and produce an export only on request.
"""
from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/p) for p in ('v24','v17','v22','final')]
import compare24
from compare import options17
from balance import *
from scipy.special import softmax
from bidirectional import compute

def decorate(k,t,original,reviews):
    idx={signature(o['outputs']):i for i,o in enumerate(original)}
    reverse=[softmax(np.array(reviews[m][k])[:,0]/3.) for m in ('reviewer','comment')]
    for o in t:
        i=idx.get(signature(o['outputs']))
        o['second']=o.get('second',0.)
        o['text']=.5*(reverse[0][i]+reverse[1][i]) if i is not None else 0.
        o['base']=o['v15']
    def modal(name):
        high=max(o[name] for o in t)
        for o in t:o['top_'+name]=int(high>0 and o[name]==high)
    for key in ('j0','second','direct','j2','share','text'):modal(key)
    for o in t:
        o['old_agree']=o['top_second']*o['top_share']
        o['new_agree']=o['top_j2']*o['top_direct']
        o['new_8']=o['top_second']*o['top_direct']
        o['new_9']=o['top_j0']*o['top_direct']
        o['reviewed']=o['top_j2']*o['top_share']
        o['coherent']=o['new_agree']*max(o['top_second'],o['top_j0'],o['top_text'])
        o['replicate']=o['top_second']*o['top_j2']
        o['strong']=min(o['direct'],o['j2'])
        o['votes']=.5*(o['share']+o['direct'])
        o['both']=min(o['share'],o['direct'])
        o['final24']=o['v15']+o['old_agree']+.5*o['text']
        o['jmean']=.5*(o['j2']+o['j0'])
        o['majority']=sorted((o['j0'],o['second'],o['j2']))[1]
        o['extension']=o['final24'] if o['original'] else o['lik']+o['direct']
        o['replace']=o['votes']+o['jmean']+o['lik']+.5*o['text']
        o['rerank']=o['votes']+o['majority']+.5*(o['lik']+o['text'])
        o['current']=o['share']+o['j0']+o['lik']+.5*o['text']
        o['base18']=o['share']+.5*o['lik']+min(o['j0'],o['second'])+.5*o['text']

def collect25(v):
    orig=json.loads((work/'replay12/runs/v12_cases.json').read_text())
    reviews=compute(orig,work/'result24/runs',('reviewer','comment'))
    d={r['task_id']:r['options'] for r in orig}
    rows=[r for r in options17(work/f'replay{v}/runs') if r['paired']]
    for r in rows:decorate(r['task_id'],r['options'],d[r['task_id']],reviews)
    return rows

def rules25():
    methods={'V15':lambda o:o['base'],'V24':lambda o:o['final24'],
             'repeat':lambda o:o['replace']+.5*(o['old_agree']+o['new_agree']),
             'fresh':lambda o:o['replace']+o['new_agree'],
             'complement':lambda o:o['rerank']+max(o['old_agree'],o['new_agree']),
             'cross':lambda o:o['rerank']+.5*(o['new_8']+o['reviewed']),
             'strict':lambda o:o['rerank']+o['old_agree'],
             'two':lambda o:o['base18']+.5*(o['old_agree']+o['new_agree']),
             'pooled':lambda o:.5*(o['final24']+o['replace']+o['new_agree']) if o['original'] else o['replace']+o['new_agree'],
             'extends':lambda o:o['extension']+.5*o['strong']}
    for signal in ('new_agree','new_8','new_9','reviewed','coherent','replicate','strong','direct','j2','majority'):
        methods['add_'+signal]=lambda o,s=signal:o['extension']+.5*o[s]
        methods['both_'+signal]=lambda o,s=signal:o['current']+.5*(o['old_agree']+o[s])
        methods['or_'+signal]=lambda o,s=signal:o['base18']+max(o['old_agree'],o[s])
    return methods
def write25(rows,name,fn):
    def read_file(p):
        with (work/p).open() as f:return {i['task_id']:json.loads(i['outputs']) for i in csv.DictReader(f)}
    final=read_file('v24_soft_agreed.csv')
    diff=0
    for r in rows:
        key=r['task_id']
        if key not in final:continue
        t=r['options']
        assert max(t,key=lambda o:o['final24'])['outputs']==final[key]
        outputs=max(t,key=fn)['outputs']
        diff+=signature(final[key])!=signature(outputs)
        final[key]=outputs
    print('Different from V24',diff)
    publish(final,work/(name+'.csv'))
if __name__=='__main__':
    v=sys.argv[1]
    rows=collect25(v)
    methods=rules25()
    check(rows,methods)
    for name in sys.argv[2:]:write25(rows,'v25_'+v+'_'+name,methods[name])
