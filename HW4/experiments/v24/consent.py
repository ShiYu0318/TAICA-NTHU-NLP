"""Cross-model concurrence and pairwise comparisons. OpenAI Codex.
Only official labels used to compare complete system variants.
"""
from compare24 import *
def consensus(rows):
    for r in rows:
        opts=r['options']
        for o in opts:
            o['text']=.5*(o['cr_reviewer_prob']+o['cr_comment_prob'])
            o['code']=o['cr_coder_norm']+1
            o['output']=o['ll']+1
            o['language']=.5*(o['code']+o['text'])
            o['common_vote']=min(o['j'],o['second'])
            o['v18']=o['share']+.5*o['ll']+o['common_vote']
            o['combined']=.5*(o['j']+o['second'])
            o['verified']=min(o['share'],o['second'])
            o['cross']=min(o['share'],o['second'],o['code'])
            o['reverse']=min(o['share'],o['second'],o['text'])
            o['rescue']=min(o['second'],o['language'])
            o['average']=np.mean([o['share'],o['j'],o['second'],o['output'],o['language']])
            o['median']=np.median([o['share'],o['j'],o['second'],o['output'],o['language']])
        # Identify agreement with the modal execution group without a probability cutoff.
        for name in ('text','code','language','output','share','j','second'):
            m=max(o[name] for o in opts)
            for o in opts:o['top_'+name]=int(o[name]==m and m>0)
        for o in opts:
            o['agreed']=o['top_second']*o['top_share']
            for name in ('text','code','language'):
                o['confirmed_'+name]=o['agreed']*o['top_'+name]
            o['verified_majority']=o['agreed']*max(o['top_text'],o['top_code'])
            o['supported_text']=min(o['top_text'],o['top_second'])*o['share']
        for family in [('j','second','share','output','language'),('j','share','output','text','code')]:
            for o in opts:
                p=sum(np.sign(sum(np.sign(o[v]-x[v]) for v in family)) for x in opts)/len(opts)
                o['pair_'+family[1]]=p
    methods={'V15':lambda o:o['base'],'V18':lambda o:o['v18']}
    for n in ('cross','reverse','rescue','verified','supported_text','median','pair_second','pair_share'):
        methods['with_'+n]=lambda o,n=n:o['base']+o[n]
        methods['vote_'+n]=lambda o,n=n:o['share']+.5*(o['j']+o['ll'])+o[n]
        methods['pooled_'+n]=lambda o,n=n:o['v18']+.5*o[n]
    for n in ('agreed','verified_majority','confirmed_code','confirmed_text','confirmed_language'):
        methods['priority_'+n]=lambda o,n=n:o['base']+3*o[n]
        methods['panel_'+n]=lambda o,n=n:o['v18']+3*o[n]
    for n in ('agreed','verified_majority','confirmed_text'):
        methods['soft_'+n]=lambda o,n=n:o['base']+o[n]+.5*o['text']
        methods['corroborate_'+n]=lambda o,n=n:o['share']+.5*(o['ll']+o['j']+o['text'])+1.5*o[n]
        methods['weighted_'+n]=lambda o,n=n:o['base']+3*o[n]+.5*o['text']
    return methods
if __name__=='__main__':
    rows=collect()
    enrich(rows,json.loads((work/'replay12/runs/v12_cases.json').read_text()))
    methods=consensus(rows)
    check(rows,methods)
    for name in sys.argv[1:]:export(rows,methods[name],'v24_'+name)
