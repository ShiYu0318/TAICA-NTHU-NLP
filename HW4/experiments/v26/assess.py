"""Compare position-balanced probabilities and reverse scoring against V24.
Only labelled problems contribute to metrics. OpenAI Codex.
"""
from pathlib import Path
import sys,json,csv
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'v24'),str(here.parent/'v22'),str(here.parent/'final')]
from consent import *
from calibrate import calculate
from scipy.special import expit

def components(data,n):
    result={}
    if 'reverse' in data:
        a=np.asarray(data['reverse'])
        assert np.array_equal(a[:,0],np.arange(n)) and (a[:,2]==a[0,2]).all()
        result['reverse']=softmax(a[:,1]/3)
        result['reverse_clipped']=np.maximum((a[:,1]-max(a[:,1]))/6,-1.)
    if 'cycle' in data:
        scores=np.zeros((n,n))
        for k,(j,score,count) in enumerate(data['cycle']):
            assert j==(k+k//n)%n and count==1
            scores[k//n,j]=score
        result['geo']=softmax(scores.mean(0))
        result['mild']=softmax(scores.mean(0)/2)
        result['arith']=softmax(scores,axis=1).mean(0)
        result['hard']=np.mean(scores==scores.max(1,keepdims=True),axis=0)
    if 'check' in data:
        a=np.array(data['check'])
        assert np.array_equal(a[:,0],np.repeat(np.arange(n),2))
        diff=a[::2,1]-a[1::2,1]
        result['correct']=expit(diff)
        result['approval']=softmax(diff/2)
    if 'reverse' in data and 'cycle' in data:
        result['views']=.5*(result['geo']+result['reverse'])
        if 'check' in data:
            result['all']=(result['geo']+result['reverse']+result['approval'])/3
    return result

def setup26():
    rows=collect()
    source=json.loads((work/'replay12/runs/v12_cases.json').read_text())
    enrich(rows,source)
    m=consensus(rows)
    root=work/'result26/runs'
    modes=[s for s in ('reverse','cycle','check') if (root/f'cal_{s}.json').exists()]
    assert modes
    result=calculate(source,root,modes)
    order={r['task_id']:r['options'] for r in source}
    for r in rows:
        key=r['task_id'];t=r['options']
        z=components({k:a[key] for k,a in result.items()},len(t))
        idx={signature(o['outputs']):i for i,o in enumerate(order[key])}
        for o in t:
            i=idx[signature(o['outputs'])]
            o['v24']=m['soft_agreed'](o)
            for name,vals in z.items():
                o[name]=vals[i]
                o['supported_'+name]=int(vals[i]==max(vals) and (o['top_second'] or o['top_share']))
    methods={'V15':lambda o:o['base'],'V24':lambda o:o['v24']}
    for name in z:
        methods['only_'+name]=lambda o,n=name:o[n]
        methods['add_'+name]=lambda o,n=name:o['v24']+.5*o[n]
        methods['mix_'+name]=lambda o,n=name:o['v24']+.5*o[n]-.5*o['j']
        methods['agree_'+name]=lambda o,n=name:o['base']+.5*(o['agreed']+o['supported_'+n]+o['text']+o[n])
        methods['joint_'+name]=lambda o,n=name:o['share']+.5*(o['ll']+o['j']+o['text']+o['agreed'])+o[n]
        methods['vote_'+name]=lambda o,n=name:o['v24']-.5*o['ll']+o[n]
    return rows,methods
def publish26(rows,name,method):
    with (work/'v24_soft_agreed.csv').open() as f:final={i['task_id']:json.loads(i['outputs']) for i in csv.DictReader(f)}
    delta=0
    for r in rows:
        key=r['task_id']
        if key not in final:continue
        assert max(r['options'],key=lambda o:o['v24'])['outputs']==final[key]
        new=max(r['options'],key=method)['outputs']
        delta+=signature(new)!=signature(final[key])
        final[key]=new
    print(name,'differences from V24',delta)
    publish(final,work/('v26_'+name+'.csv'))

if __name__=='__main__':
    rows,methods=setup26()
    check(rows,methods)
    for name in sys.argv[1:]:publish26(rows,name,methods[name])
