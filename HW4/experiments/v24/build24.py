"""Generate V24 from the clean V15 replay, with a fresh report in the original template.
OpenAI Codex. Run without --deliver to build an isolated test fixture only.
"""
from pathlib import Path
import sys,json,zipfile,hashlib
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'final'))
import build as v
w=v.work
src=w/'package15'
target=w/('deliver24' if '--deliver' in sys.argv else 'trial24')
target.mkdir(exist_ok=True)
book=json.loads((src/(v.name+'.ipynb')).read_text())
cells=book['cells']
def code(i):return ''.join(cells[i]['source'])
def setcell(i,s):cells[i]['source']=s.splitlines(True)
def add(t,s):
    c=dict(cell_type=t,metadata={},id='stage-'+str(len(cells)),source=s.splitlines(True))
    if t=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
def additional(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
extras=[w/'replay12/runs'/f'v12_second_{i}.json' for i in (1,2)]
extras+=[w/'result24/runs'/f'bidi_{m}.json' for m in ('reviewer','comment')]
hashes={f.name:additional(f) for f in extras}
setcell(1,code(1).replace('cache = Path("runs")','expected.update('+repr(hashes)+')\ncache = Path("runs")'))
setcell(8,'## First decision with execution, judge votes and assertion likelihoods')
s=code(14)
assert s.startswith('%%writefile diverse.py')
p=(here.parent/'v12/v12b_pipeline.py').read_text()
judge=p[p.index('def answers(row, options):'):p.index('def judge_author(')]+'JUDGES = dict(second=(judge_wording, THINK3))\n'+p[p.index('def ask_judge('):p.index('def add_likelihood(')]
s=s.replace('def add_likelihood(',judge+'def add_likelihood(')
s=s[:s.index('    return {r["task_id"]: t for r,t in unknown}')]+'''    second = [ask_judge(cases, "second", seed) for seed in (1, 2)]
    for i, (_, opts) in enumerate(cases):
        for j, o in enumerate(opts):
            o["second"] = sum(picks[i] == j for picks in second) / len(second)
    return [dict(task_id=r["task_id"], options=opts) for r, opts in cases]
'''
s=s.replace('coder likelihoods for V15','coder likelihoods and a second judge for V24')
setcell(14,s)
del cells[15:]
add('markdown','## Check whether the program explains the task\nUse two reverse prompts from the same frozen coder. The replay path verifies every prompt and option order before using the cached scores.')
b=(here/'bidirectional.py').read_text()
b=b[:b.index("    elif mode=='coder':")]+b[b.index("    elif mode=='comment':"):]
b=b.replace("('reviewer','coder','comment')","('reviewer','comment')").replace('Forward and reverse likelihood','Reverse likelihood')
add('code','%%writefile bidirectional.py\n'+b)
add('markdown','## Select one complete output vector per task')
add('code','''import prepare, v10, diverse, bidirectional
import numpy as np
from scipy.special import softmax
from lib import signature, publish
prepare.prepare()
final, previous = v10.solve()
expanded = diverse.solve()
modes = ('reviewer', 'comment')
reviews = bidirectional.compute(expanded, cache, modes, replay=REPLAY)

def decide(key, old, options):
    before = {signature(o['outputs']): o for o in old}
    index = {signature(o['outputs']): i for i, o in enumerate(options)}
    # Keep the earlier order on ties, including its representative for numerical ties.
    order = [v for v in dict.fromkeys([*before, *index]) if v in index]
    share = max(o['share'] for o in options)
    vote = max(o['second'] for o in options)
    reverse = [softmax(np.array(reviews[m][key])[:, 0] / 3.) for m in modes]
    def score(v):
        i = index[v]
        o = options[i]
        judge = before.get(v, {}).get('judge', 0.)
        agreed = int(o['share'] == share and share > 0 and o['second'] == vote and vote > 0)
        probability = .5 * (reverse[0][i] + reverse[1][i])
        return o['share'] + o['lik_coder'] + judge + agreed + .5 * probability
    best = max(order, key=score)
    return before.get(best, options[index[best]])['outputs']

for row in expanded:
    key = row['task_id']
    if key in previous:
        final[key] = decide(key, previous[key], row['options'])
publish(final, 'submission.csv')
print('Output', Path('submission.csv').resolve())''')
answers=v.answers.copy()
answers[0]=answers[0].replace('this likelihood feature.', 'this likelihood feature for the first decision.')
answers[0]+="""

**Expanded pool.** The same 7B coder draws eight samples per task at temperature 0.7 for each of three formats, chat with examples, [MBPP-style completion](https://arxiv.org/abs/2108.07732) and plain Python completion. I pool them with the initial samples, retry failures with common imports and normalize iterators and regex matches for JSON. I retain up to six groups. I revisit a first-stage dispute only if at least two groups remain in the second pool and its leader has less than 85% support.

**Final decision.** For each expanded group I add its execution share, its scaled assertion log likelihood and the fraction of 9B votes for the same output vector in the first pool (zero if absent). The 8B model also judges the expanded groups twice with shuffled options. A group gets one extra point when it ties for or wins first place in both execution share and 8B votes, with positive support from each.

I adapt the reverse direction of [Coder–Reviewer](https://arxiv.org/abs/2211.16490). With two train examples, the 7B model scores how likely the original task description is after seeing the group's representative program. I use two formats, a task heading and a Python comment. In each format I divide the total log probabilities by three and apply softmax across groups. I add half the mean of the two probabilities to the score. The highest score wins, with the original group order breaking ties. The final outputs always come from one executed program per task."""
answers[2]="""I compared decoding settings on the same 31 dev tasks with the 0.8B zero-shot model. Greedy decoding solved 12. With top-p 0.95 and seeds 2026, 2027 and 2028, temperature 0.25 solved 14, 14 and 12 tasks (mean 13.33). Temperature 0.65 solved 9, 9 and 12 (mean 10). The numbers solved at least once were 18 and 16 respectively. Those counts describe coverage with a reference oracle. A real selector still has to identify a correct sample. In this small experiment modest sampling improved the average over greedy decoding, while increasing temperature further hurt it. I did not try beam search. Two beams that differ only in variable names contribute the same execution result.

"""+answers[2].split('\n\n',1)[1]
answers[3]="""**Results.** The public score was 0.9400 for the first decision. Adding the expanded pool with its execution share, assertion likelihood and matched first-stage judge votes raised this to 0.9450. Adding the 8B agreement bonus and reverse scoring changed eight of 600 selections and scored 0.9500. The private score is unknown.

The expanded pool contained a correct option for 122 of 131 train and dev tasks with usable reference outputs. The leading group solved 107. On the 45 labelled tasks disputed in both pools, 38 had a correct expanded option. The first decision solved 28, the expanded rule without the two additions solved 32 and the final rule solved 33. The agreement bonus alone also reached 33, so these results do not isolate a gain from reverse scoring. The first and second decisions were compared using the same reference normalization. These small samples informed model selection.

I also compared generated checks inspired by [CodeT](https://arxiv.org/abs/2207.10397) and partial agreement inspired by [SRank](https://arxiv.org/abs/2311.03366) on a separate enlarged candidate pool. On the same 45 problems the generated checks alone solved 21. A rule combining overlap, judge agreement and likelihood solved 31. I excluded those auxiliary generations from the final pipeline.

"""+answers[3].replace('**What changed the score.**','**First decision.**').replace('The public score refers to the selected three-signal CSV.', 'The reported score is for the final decision including the 8B agreement bonus and both reverse prompts.')
answers[4]=answers[4].replace('helped select submissions','reviewed research papers, helped select submissions')
add('markdown',v.fill('0.9500',answers))
for c in cells:
    if c['cell_type']=='code':
        t=''.join(c['source'])
        compile(t.split('\n',1)[1] if t.startswith('%%writefile') else t,c['id'],'exec')
out=target/(v.name+'.ipynb')
out.write_text(json.dumps(book,ensure_ascii=False,indent=1))
with zipfile.ZipFile(src/(v.name+'.zip')) as old,zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    z.write(out,out.name)
    for name in old.namelist():
        if name.startswith('runs/'):z.writestr(name,old.read(name))
    for f in extras:z.write(f,'runs/'+f.name)
    assert len(z.namelist())==33
print(target,'32 caches and 1 notebook')
