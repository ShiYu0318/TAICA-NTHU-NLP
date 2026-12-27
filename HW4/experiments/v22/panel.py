"""Panel of independent draws, ranking whole programs. Only compare on labels.
OpenAI Codex using frozen Qwen outputs generated in previous experiments.
"""
from balance import *
sys.path.insert(0,str(here.parent/'v17'))
from compare import options17
def augment(rows):
    for r in rows:
        for o in r['options']:
            o['base']=o['v15']
            o['second']=o.get('second',0.)
            o['both']=.5*(o['j0']+o['second'])
            o['pooled']=(o['j0']+o['second']+o['j2'])/3
            o['review']=.5*(o['second']+o['j2'])
            o['median']=sorted([o['j0'],o['second'],o['j2']])[1]
            o['veto']=min(o['j0'],o['second'])
            o['one']=max(o['j0'],o['second'])
            o['rescue']=max(o['veto'],min(o['direct'],o['j2']))
            o['boost']=.5*(o['veto']+o['j0'])
            o['avg']=.5*(o['j0']+o['pooled'])
            o['ll']=o['lik']
            o['raw']=o['lik_direct17_raw'] if 'lik_direct17_raw' in o else o['lik_coder_raw']
        high=max(o['raw'] for o in r['options'])
        for o in r['options']:
            o['penalty']=-math.log1p(max(0.,high-o['raw'])/6)
            o['likmix']=.5*(o['ll']+o['penalty'])
            o['vote']=.75*o['share']+.25*o['direct']
def signals():
    methods={'V15':lambda o:o['base']}
    for j in ('j0','both','pooled','review','median','veto','one','rescue','boost','avg'):
        for name in ('ll','likmix','half','direct'):
            def select(o,j=j,name=name):
                s=o['share'] if name!='direct' else o['vote']
                score=o['likmix'] if name=='likmix' else o['ll']
                return s+o[j]+score*(.5 if name=='half' else 1.)
            methods[j+'_'+name]=select
    return methods
if __name__=='__main__':
    version=sys.argv[1]
    data=options17(work/f'replay{version}/runs')
    augment(data)
    rows=[r for r in data if r['paired']]
    methods=signals()
    check(rows,methods)
    for name in sys.argv[2:]:export(rows,methods[name],f'panel{version}_'+name)
