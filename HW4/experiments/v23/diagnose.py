"""Author: OpenAI Codex. Report accuracy and correctable errors on labelled tasks.
No held-out competition data is included in any statistic.
"""
from consensus import *
def report(version):
    cases,methods=load(version,'label')
    dev_ids={r['task_id'] for r in dev}
    rules={
      "V15": lambda o:o['base'],
      "Execution":lambda o:o['share'],
      "Generation":lambda o:o['direct'],
      "Coder LL":lambda o:o['ll0'] if 'll0' in o else o['lik_coder'],
      "V10 judge":lambda o:o['j0'],
      "V12 judges":lambda o:o['j1'],
      "V17/21 judge":lambda o:o['j2'],
      "8B judge":lambda o:o.get('second',0.),
      "SRank":lambda o:o['srank'],
      "Test pass":lambda o:o['passrate'],
      "Dual":lambda o:o['dual'],
      "Agree overlap":methods['agree_overlap'],
    }
    print("Labelled cases",len(cases),"dev",sum(r['task_id'] in dev_ids for r in cases))
    all_options=[r['options'] for r in cases]
    scores={}
    for name,fn in rules.items():
        scores[name]=np.array([max(t,key=fn)['ok'] for t in all_options],bool)
    oracle=np.array([any(o['ok'] for o in t) for t in all_options])
    inside=np.array([any(o['ok'] and o['original'] for o in t) for t in all_options])
    print('Available',inside.sum(),'expanded',oracle.sum())
    base=scores['V15']
    for name,correct in scores.items():
        print(f"{name:16s} {correct.sum():2d}  extra {(~base&correct).sum()} lost {(base&~correct).sum()} corr {np.corrcoef(base,correct)[0,1]:.2f}")
    who=list(scores)[4:8]
    print('Pearson correlations between judge correctness indicators')
    print(np.round(np.corrcoef([scores[n].astype(float) for n in who]),2))
    print('Any judge correct',np.stack([scores[n] for n in who]).any(0).sum())
    print('Oracle across methods',np.stack(list(scores.values())).any(0).sum())
if __name__=='__main__':report(sys.argv[1])
