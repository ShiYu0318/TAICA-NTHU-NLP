"""V15. Match by entire output signatures within one task. By Codex and Claude."""
from combine import *
from lib import publish,ids,lookup
import csv
def read(path):
    with path.open() as f:return {r["task_id"]:json.loads(r['outputs']) for r in csv.DictReader(f)}
def decide(v10,cases,path):
    predictions=read(v10)
    assert list(predictions)==ids
    for r in cases:
        opts=r["options"]
        candidate=max(opts,key=lambda o:o["b"]+o["j"]+o["y"])
        assert candidate['b']>0
        values=candidate['outputs']
        assert len(values)==len(lookup[r["task_id"]]["inputs"])
        predictions[r["task_id"]]=values
    publish(predictions,path)
    return predictions
if __name__=='__main__':
    work=base/'runs/resume'
    p=work/'v15.csv'
    a=work/'replay10/v10_share_judge_coder.csv'
    chosen=decide(a,paired(False),p)
    for alt in (a,work/'v13.csv',work/'replay12/vote.csv'):
        other=read(alt)
        print(alt.name,'differences',sum(signature(chosen[k])!=signature(other[k]) for k in ids))
    assert read(p)==chosen
