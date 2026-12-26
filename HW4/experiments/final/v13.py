"""V13. Prefer output judgements, breaking ties by execution vote. AI assistance from OpenAI Codex and Claude."""
import json,csv
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parents[2]
base=here/'runs/resume'
def rows(path):
    with path.open() as f:return {r['task_id']:json.loads(r['outputs']) for r in csv.DictReader(f)}
def generate():
    # Use only candidates recomputed from the V10 model responses and WASI execution.
    prev=base/'replay10'
    pred=rows(prev/'v10_share.csv')
    judge=json.loads((prev/'runs/v10_cases.json').read_text())
    assert len(judge)==216
    stats=Counter()
    for r in judge:
        opts=r['options']
        winner=max(opts,key=lambda o:(o['judge'],o['share']))
        if 'ok' in winner:
            stats.update(total=1,correct=winner['ok'],vote=opts[0]['ok'])
        else:
            assert pred[r['task_id']]==opts[0]['outputs']
            pred[r['task_id']]=winner['outputs']
    print(stats)
    test={r['task_id']:len(r['inputs']) for r in map(json.loads,(here/'data/test.jsonl').read_text().splitlines())}
    assert set(pred)==set(test) and all(len(v)==test[k] for k,v in pred.items())
    assert list(pred)==list(rows(here/'submission.csv'))
    with (base/'v13.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['task_id','outputs'])
        for k,v in pred.items():writer.writerow([k,json.dumps(v,allow_nan=False,ensure_ascii=True)])
    for path in [here/'submission.csv',base/'orig9/submission.csv',base/'orig10/v10_share_judge.csv',base/'orig10/v10_share.csv']:
        other=rows(path)
        print(path.name,sum(pred[k]!=v for k,v in other.items()))
if __name__=='__main__':generate()
