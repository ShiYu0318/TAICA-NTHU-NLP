"""Assemble V15 from the verified V10 notebook and the V12b multi-format stage.
Written with OpenAI Codex and Claude. Keep the original report template.
"""
from pathlib import Path
import sys,hashlib,zipfile,json
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'final'))
import build as v
dest=v.work/'package15'
dest.mkdir(exist_ok=True)
extra=[v.work/'replay12/runs'/f for f in ('v11_coder_all.json','v12_likelihood_coder.json')]
assert (v.work/'v15.csv').is_file()
book=json.loads((v.dest/(v.name+'.ipynb')).read_text())
cells=book['cells']
def code(i):return ''.join(cells[i]['source'])
def set_cell(i,s):cells[i]['source']=s.splitlines(True)
def add(t,s):
    c=dict(cell_type=t,metadata={},id='stage-'+str(len(cells)),source=s.splitlines(True))
    if t=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in extra}
set_cell(1,code(1).replace('cache = Path("runs")','expected.update('+repr(hashes)+')\ncache = Path("runs")'))
i=next(i for i in range(len(cells)) if code(i).startswith('%%writefile v10.py'))
set_cell(i,code(i).replace('    publish(final, "submission.csv")','    return final, {r["task_id"]: t for r,t in unknown}'))
assert 'prepare.prepare()' in code(-2)
del cells[-2:]
stage=here.parent/'v12'
p=(stage/'v12b_pipeline.py').read_text()
p=p[:p.index('def answers(row, options):')]+p[p.index('def add_likelihood('):]
p=p[:p.index('# ---------- Ranker')]+p[p.index('def solve(n=8'):]
p=p[:p.index('    picks, history, longest')]+'''    return {r["task_id"]: t for r,t in unknown}
'''
p=p.replace('def solve(n=8, settled=.85, seeds=4, hours=10.5):','def solve(n=8, settled=.85):')
p=p.replace('two judge models and test likelihoods, combined by a fitted ranker','coder likelihoods for V15')
p=p.replace('    first_pass()','    # The common stages were already prepared from the same model revisions.')
p=p[:p.index('def first_pass():')]+p[p.index('def load_cache(runs):'):]
add('markdown','## Additional prompt formats and execution groups')
add('code','%%writefile genall.py\n'+(stage/'v12b_genall.py').read_text())
add('code','%%writefile diverse.py\n'+p)
add('markdown','## Combine groups within each task and export')
add('code','''import prepare, v10, diverse
from lib import signature, publish
prepare.prepare()
final, previous = v10.solve()
expanded = diverse.solve()
for key, options in expanded.items():
    if key not in previous:
        continue
    # Compare the actual vector, since option letters change with the candidate set.
    judgement = {signature(o["outputs"]):o["judge"] for o in previous[key]}
    def support(o):
        return o["share"] + o["lik_coder"] + judgement.get(signature(o["outputs"]),0.)
    selected = max(options, key=support)
    # In case of an exact tie the original group's order comes first.
    tied = {signature(o["outputs"]): o for o in options if support(o)==support(selected)}
    for old in previous[key]:
        match = tied.get(signature(old["outputs"]))
        if match is not None:
            selected = match
            break
    # Equal signatures can differ in floating-point spelling. Preserve the first representative.
    chosen = signature(selected["outputs"])
    final[key] = next((o["outputs"] for o in previous[key] if signature(o["outputs"])==chosen),selected["outputs"])
publish(final, "submission.csv")
print("Output", Path("submission.csv").resolve())''')
answers=v.answers.copy()
answers[0]=answers[0].replace('I used three frozen models','I used three frozen models').replace('A nonnegative conditional logistic regression combines vote share, judge frequency and this likelihood feature.', 'A nonnegative conditional logistic regression combines vote share, judge frequency and this likelihood feature for the first decision.')
answers[0]+="""

**Second decision.** I sample the same coder eight times at temperature 0.7 in each of three formats (chat with examples, [MBPP-style completion](https://arxiv.org/abs/2108.07732) and plain Python completion). I combine those programs with the initial samples. If execution fails I retry with common imports and convert iterators and regular expression matches to JSON-compatible values. I recompute the vote on this pool, keep up to six output groups and score assertions with the same coder. I use this second decision only if the first pool has conflicting results and the second pool also has competing groups with less than 85% support for the leader. For each second-pool option the new score is its vote share plus its scaled log likelihood plus its first-pool judge frequency (zero if absent). I match options by all call results within the same problem. This reuses judgments even if option letters change. All three models run with their original revisions in both stages."""
answers[3]=answers[3].replace('The public score refers to the selected three-signal CSV.','The public score refers to the two-stage method.').replace('On the 49 labelled','In the first stage, on the 49 labelled')
answers[3]="""**Final result.** The two-stage system scored 0.9450 on the public leaderboard, up from 0.9400 for the first decision alone. Eight of 600 predictions changed. A separate judge-first variant also scored 0.9400.

On the 131 train and dev tasks with usable normalized reference outputs in the second stage, 122 had at least one correct option in the shortlist and 107 were solved by the leading group. On the 45 tasks disputed in both stages, the first decision got 28 correct, the judge-first rule 29 and the combined rule 32. I used the same normalized reference for comparing both stages, including boolean conversion for match objects. I compared several combinations on these 45 cases and chose this one, so the observed improvement is exploratory. The private result is unknown.

"""+answers[3]
answers[3]=answers[3].replace('The gain versus the likelihood-only system is 1.5 percentage points.', 'The first-stage gain versus the likelihood-only system is 1.5 percentage points.')
add('markdown',v.fill('0.9450',answers))
out=dest/(v.name+'.ipynb')
out.write_text(json.dumps(book,ensure_ascii=False,indent=1))
with zipfile.ZipFile(v.dest/(v.name+'.zip')) as src,zipfile.ZipFile(out.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
    z.write(out,out.name)
    for f in src.namelist():
        if f.startswith('runs/'): z.writestr(f,src.read(f))
    for f in extra:z.write(f,'runs/'+f.name)
    print(len(z.namelist()),'files')
