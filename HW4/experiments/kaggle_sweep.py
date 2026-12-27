# Prompt-format and model sweep on labelled train/dev tasks only. AI disclosure: written with assistance from Anthropic Claude.
from lib import *
import os, shutil, signal
from multiprocessing.pool import ThreadPool as Pool
labelled = dev+train
START = time.time()
def log(*a): print(f"[{(time.time()-START)/60:.0f} min]", *a, flush=True)

def drop_tests(source):
    """Remove top-level asserts, prints and main blocks that a model adds after its function."""
    try: tree = ast.parse(source)
    except (SyntaxError, ValueError): return source
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Try)
    tree.body = [n for n in tree.body if isinstance(n, keep)]
    return ast.unparse(tree)+"\n"

# Second chance for programs without usable output: common imports, and values that JSON cannot hold.
PRELUDE = ("import re, math, heapq, itertools, collections, functools, operator, string, bisect, sys, copy\n"
           "from collections import *\nfrom itertools import *\nfrom functools import reduce\nfrom math import *\nfrom heapq import *\n"
           "from typing import *\nfrom operator import itemgetter\npow = __builtins__['pow'] if isinstance(__builtins__, dict) else __builtins__.pow\n")
SOFT_RUNNER = ANSWER_RUNNER.replace("import sys\n", "import sys\nimport re\nimport types\n", 1).replace(
    "    emit(dumps(", "    if any(isinstance(o, re.Match) for o in outputs):\n        outputs = [bool(o) for o in outputs]\n    emit(dumps(", 1).replace(
    "def normalize(value):\n", "ITERATORS = (map, filter, zip, range, reversed, enumerate, types.GeneratorType, type({}.keys()), type({}.values()), type({}.items()))\ndef normalize(value):\n    if isinstance(value, ITERATORS):\n        value = list(value)\n", 1)
def outputs_of(row, source):
    row = dict(row, inputs=calls(row))
    out = collect_outputs(row, source)
    if out or not source: return out
    payload = json.dumps([PRELUDE+source, row["entry_point"], row["inputs"]], ensure_ascii=True)
    result = run_in_sandbox(["-c", SOFT_RUNNER, payload], deadline_s=3., fuel=2_000_000_000, memory_bytes=256*1024**2, output_bytes=512*1024)
    if result.exit_code != 0 or result.trapped or result.truncated: return []
    try: values = json.loads(result.stdout)
    except (ValueError, RecursionError): return []
    return values if type(values) is list and len(values) == len(row["inputs"]) else []

def split_prompt(row):
    text, sig = row["prompt"].split("Implement this Python function:\n")
    return text.strip(), sig.strip()
def shown(row): return "\n".join(row["entry_point"]+re.sub(r",\s*\)$", ")", c) for c in calls(row))[:1000]

def raw_mbpp(row, k=3):
    """The prompt format of Austin et al. (arXiv:2108.07732), with argument tuples in place of the asserts."""
    def head(r): return f"You are an expert Python programmer, and here is your task: {split_prompt(r)[0]} Your code should pass these tests:\n\n{shown(r)}\n[BEGIN]\n"
    return "".join(head(r)+r["code"].strip()+"\n[DONE]\n\n" for r in reversed(neighbours(row, k)))+head(row)
def raw_file(row, k=3):
    """A plain source file: comment, function, comment, function."""
    done = "".join("# "+split_prompt(r)[0].replace("\n", " ")+"\n"+r["code"].strip()+"\n\n\n" for r in reversed(neighbours(row, k)))
    return done+"# "+split_prompt(row)[0].replace("\n", " ")+"\n"+split_prompt(row)[1]
FORMATS = {
    "chat3": lambda r: dict(messages=chat(r, 3)),
    "chat0": lambda r: dict(messages=chat(r, 0)),
    "mbpp":  lambda r: dict(raw=raw_mbpp(r), stop=["[DONE]", "[BEGIN]", "You are an expert"]),
    "file":  lambda r: dict(raw=raw_file(r), stop=["\n\n\n", "\nprint", "\nassert", "```"]),
}
def program(row, fmt, text):
    if fmt.startswith("chat"): return drop_tests(clean_code(text.split("</think>")[-1], row))
    if fmt == "file": return drop_tests(split_prompt(row)[1]+text.split("```")[0]+"\n")
    return drop_tests(textwrap.dedent(text.replace("```python", "").replace("```", "")).strip()+"\n")

def check(task):
    i, src = task
    return outputs_of(labelled[i], src)
gold = [signature(outputs_of(r, r["code"])) for r in labelled]
valid = [i for i, g in enumerate(gold) if g]

def run(name, spec, formats, n=8, temp=.7):
    out = CACHE/f"sweep_{name}.json"
    if not out.exists():
        jobs = [dict(FORMATS[f](r), n=n, temp=temp, seed=17) for f in formats for r in labelled]
        path = CACHE/f"sweep_{name}_spec.json"
        path.write_text(json.dumps(dict(spec, jobs=jobs, out=str(out))))
        with (CACHE/f"sweep_{name}.log").open("w") as f:
            child = subprocess.Popen([sys.executable, "-u", "genraw.py", str(path)], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try: child.wait(35*60)
            except subprocess.TimeoutExpired: log(name, "timed out")
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        text = (CACHE/f"sweep_{name}.log").read_text(errors="replace").replace("\r", "\n")
        log(name, *re.findall("TOKENS.*", text))
        if not out.exists(): return print("\n".join(x[:250] for x in text.split("\n") if "rror" in x)[-1500:], flush=True)
        time.sleep(4)
    texts = json.loads(out.read_text())["texts"]
    for a, f in enumerate(formats):
        group = texts[a*len(labelled):(a+1)*len(labelled)]
        sources = [[program(r, f, t) for t in ts] for r, ts in zip(labelled, group)]
        todo = sorted({(i, s) for i, ss in enumerate(sources) for s in ss})
        with Pool(4) as pool: made = dict(zip(todo, pool.map(check, todo, chunksize=4)))
        table = [[made[i, s] for s in ss] for i, ss in enumerate(sources)]
        ALL[f"{name}/{f}"] = table
        score(f"{name}/{f}", [f"{name}/{f}"])
    (CACHE/"sweep_outputs.json").write_text(json.dumps(ALL))

def score(label, keys, weights=None):
    """Mean sample accuracy, accuracy of the vote, and share of tasks where any sample is right."""
    mean = vote = cover = 0
    for i in valid:
        c = Counter(); total = 0
        for k in keys:
            outs = [signature(o) for o in ALL[k][i]]
            w = (weights or {}).get(k, 1.)*min(2., math.sqrt(len(outs)))/len(outs)
            for o in outs:
                total += 1; mean += (o == gold[i])/len(outs)/len(keys)
                if o: c[o] += w
        vote += bool(c) and c.most_common(1)[0][0] == gold[i]
        cover += gold[i] in c
    log(f"{label:28s} sample {mean/len(valid):.3f} vote {vote/len(valid):.3f} any {cover/len(valid):.3f}")
    return vote, cover

ALL = {}
def cached(root):
    """Earlier labelled samples of the reasoning model, for measuring what a new source adds."""
    for name, shots in dict(qwen=3, qwen0=0, qwen3=3, coder=3).items():
        texts = json.loads((Path(root)/f"label_{name}.json").read_text())["texts"]
        n = len(texts)//len(labelled)
        tasks = [(i, drop_tests(clean_code(texts[s*len(labelled)+i].split("</think>")[-1], labelled[i]))) for s in range(n) for i in range(len(labelled))]
        with Pool(4) as pool: outs = pool.map(check, tasks, chunksize=4)
        ALL["v9/"+name] = [[outs[s*len(labelled)+i] for s in range(n)] for i in range(len(labelled))]
        score("v9/"+name, ["v9/"+name])

def main(plan, hours=2.6):
    log("labelled tasks with usable reference output", len(valid), "of", len(labelled))
    cached("runs")
    base = ["v9/qwen", "v9/qwen0"]
    W = {"v9/qwen": 1.2, "v9/qwen0": 1.}
    score("qwen+qwen0", base, W); score("V9 set", [*base, "v9/qwen3", "v9/coder"], W)
    for name, spec, formats in plan:
        if (time.time()-START)/3600 > hours: log("no time for", name); continue
        try: run(name, spec, formats)
        except Exception as e: log(name, "failed", repr(e)[:300])
        shutil.rmtree(Path.home()/".cache/huggingface/hub", ignore_errors=True)
        for k in [k for k in ALL if k.startswith(name+"/")]: score("  qwen+qwen0+"+k, [*base, k], W)
    keys = [k for k in ALL if not k.startswith("v9/")]
    res = []
    for a in keys:
        for b in keys:
            if a < b:
                hit = 0
                for i in valid:
                    c = Counter()
                    for k in (*base, a, b):
                        for o in map(signature, ALL[k][i]):
                            if o: c[o] += W.get(k, .8)*min(2., math.sqrt(len(ALL[k][i])))/len(ALL[k][i])
                    hit += bool(c) and c.most_common(1)[0][0] == gold[i]
                res.append((hit, a, b))
    for r in sorted(res, reverse=True)[:25]: log("with qwen+qwen0:", *r)
