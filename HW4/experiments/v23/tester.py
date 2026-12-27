"""Cross-check execution clusters on self-generated examples, inspired by CodeT.
https://arxiv.org/abs/2207.10397 . Implementation by OpenAI Codex.
Only literal comparisons are accepted. Generated code runs inside the course WASI sandbox.
"""
import ast, json,re,sys,math
from multiprocessing.pool import ThreadPool
from collections import Counter
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'v17'),str(here.parent/'final')]
from compare import options17,work,groups
from lib import train,dev,test,run_in_sandbox,signature,ANSWER_RUNNER

def literal_checks(text,entry):
    for s in text.splitlines():
        s=s.strip().strip('`').strip()
        if not s.startswith('assert ') or len(s)>1200:continue
        try:
            node=ast.parse(s).body[0].test
            if not isinstance(node,ast.Compare) or len(node.ops)!=1 or not isinstance(node.ops[0],(ast.Eq,ast.Is)):continue
            left,right=node.left,node.comparators[0]
            if isinstance(right,ast.Call):left,right=right,left
            if not isinstance(left,ast.Call) or not isinstance(left.func,ast.Name) or left.func.id!=entry or left.keywords:continue
            args=tuple(ast.literal_eval(x) for x in left.args)
            expected=ast.literal_eval(right)
            json.dumps([args,expected],allow_nan=False)
            yield repr(args),expected
        except (ValueError,TypeError,RecursionError,SyntaxError,AttributeError,OverflowError):continue

def collect_tests(directory,rows):
    order=list(json.loads((directory/'direct17_candidates.json').read_text()))
    batch={k:[] for k in rows}
    for name,sty in [('nine',0),('eight',1),('code',2)]:
        f=directory/f'direct17_{name}.json'
        if not f.exists():continue
        texts=json.loads(f.read_text())['texts']
        for key,results in zip(order,texts[sty*len(order):(sty+1)*len(order)],strict=True):
            if key not in rows:continue
            for text in results:
                found=next(literal_checks(text,rows[key]['entry_point']),None)
                if found:batch[key].append(found)
    return batch

def run_checks(task):
    row,source,tests=task
    if not tests:return []
    args=list(dict.fromkeys(t[0] for t in tests))
    # Recover from invalid generated test inputs without terminating the group.
    runner=ANSWER_RUNNER.replace('            outputs.append(normalize(candidate(*ast.literal_eval(arg))))','''            try:
                value=normalize(candidate(*ast.literal_eval(arg)))
                dumps(value,allow_nan=False)
                outputs.append([value])
            except BaseException:
                outputs.append([])''')
    payload=json.dumps([source,row['entry_point'],args],ensure_ascii=True)
    obj=run_in_sandbox(['-c',runner,payload],deadline_s=3.,fuel=2_000_000_000,memory_bytes=256*1024**2,output_bytes=512*1024)
    if obj.exit_code or obj.trapped or obj.truncated:return [0]*len(tests)
    try:
        values=dict(zip(args,json.loads(obj.stdout),strict=True))
        return [int(signature(values[a])==signature([y])) for a,y in tests]
    except (ValueError,TypeError,RecursionError,KeyError):return [0]*len(tests)

def grade(rows,directory,split):
    known={r['task_id']:r for r in (train+dev if split=='label' else test)}
    data=[r for r in rows if r['task_id'] in known]
    tests=collect_tests(directory,known)
    tasks=[(known[r['task_id']],o['source'],tests[r['task_id']]) for r in data for o in r['options']]
    if split=='label':print('Labelled cases',len(data),'votes',sum(len(tests[r['task_id']]) for r in data),'executions',len(tasks),flush=True)
    with ThreadPool(3) as pool:res=iter(pool.map(run_checks,tasks,chunksize=1))
    return {r['task_id']:[next(res) for o in r['options']] for r in data}

if __name__=='__main__':
    v,part=sys.argv[1:3]
    source=work/f'replay{v}/runs'
    rows=options17(source)
    out=grade(rows,source,part)
    (work/f'checks_{part}_{v}.json').write_text(json.dumps(out))
    print('Done',part)
