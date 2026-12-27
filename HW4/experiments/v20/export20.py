"""Map conditional log probabilities to executable programs. Only labelled rows are scored."""
from eval20 import *
sys.path.insert(0,str(root/"experiments/v18"))
from reliability import set_features
def methods():
    return {
       'doc':lambda o:o['share']+o['j0']+o['doc_ll'],
       'doc_mix':lambda o:o['share']+o['j0']+.5*(o['doc_ll']+o['lik']),
       'doc_cross':lambda o:o['share']+o['unanimity']+.5*o['doc_ll'],
       'doc_models':lambda o:o['share']+o['cross']+o['doc_ll'],
       'doc_early':lambda o:o['share']+o['early']+o['doc_ll'],
       'doc_blend':lambda o:o['share']+.5*o['j0']+.5*o['j1']+o['doc_ll'],
       'doc_pool':lambda o:o['share']+o['j0']+(o['doc_ll']+o['raw_ll']+o['lik'])/3,
       'doc_strict':lambda o:o['share']+o['unanimity']+.25*(o['lik']+o['doc_ll'])
    }

if __name__=='__main__':
    rows=collect('12')
    set_features(rows,work/'result12/runs')
    known=[r for r in rows if 'ok' in r['options'][0]]
    unknown=[r for r in rows if 'ok' not in r['options'][0]]
    enrich(known,'label',('doc','raw'))
    evaluate(known,methods())
    if sys.argv[1:]:
        enrich(unknown,'test',('doc','raw'))
        for key in sys.argv[1:]:
            with (work/'v15.csv').open() as f:preds={r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
            diff=0
            for r in unknown:
                k=r['task_id']
                if not r['paired'] and key in ('doc','doc_mix','doc_pool'):continue
                best=max(r['options'],key=methods()[key])['outputs']
                diff+=signature(preds[k])!=signature(best)
                preds[k]=best
            print(key,'changed',diff)
            publish(preds,work/('v20_'+key+'.csv'))
