# V11: varied few-shot formats, automatic output repair, two judges and test likelihoods, combined by a fitted ranker.
# AI disclosure: written with assistance from Anthropic Claude.
from lib import *
import os, random, signal
from multiprocessing.pool import ThreadPool
import numpy as np
from scipy.optimize import minimize
sys.set_int_max_str_digits(0)

QWEN = ["Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"]
CODER = ["Qwen/Qwen2.5-Coder-7B-Instruct", "c03e6d358207e414f1eca0bb1891e29f1db0e242"]
THIRD = {  # Base models, 7.6B and 8.3B parameters. One of them is chosen on labelled tasks, so at most three checkpoints are used.
    "qwenbase": ["Qwen/Qwen2.5-Coder-7B", "0396a76181e127dfc13e5c5ec48a8cee09938b02"],
    "seedbase": ["ByteDance-Seed/Seed-Coder-8B-Base", "049f843238b40ea67671836204f3d8585a679327"],
}
FAMILY = {"qwen": "qwen", "qwen0": "qwen", "coder": "coder", "coder/chat3": "coder", "coder/mbpp": "coder", "coder/file": "coder",
          "qwenbase/mbpp": "third", "qwenbase/file": "third", "seedbase/mbpp": "third", "seedbase/file": "third"}
labelled = dev+train
START = time.time()
def log(*a): print(f"[{(time.time()-START)/3600:.2f} h]", *a, flush=True)

def run_worker(name, jobs, limit_hours=4, **options):
    """Generate in a separate process, so GPU memory is released. Finished stages are reused from the cache."""
    out = CACHE/(name+".json")
    if not out.exists():
        spec, path = CACHE/(name+"_jobs.json"), CACHE/(name+".log")
        spec.write_text(json.dumps(dict(jobs=jobs, out=str(out), **options)))
        with path.open("w") as f:
            child = subprocess.Popen([sys.executable, "-u", "genall.py", str(spec)], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try: child.wait(limit_hours*3600)
            except subprocess.TimeoutExpired: log(name, "stopped after", limit_hours, "hours")
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        text = path.read_text(errors="replace").replace("\r", "\n")
        log(name, *re.findall("TOKENS.*", text))
        if not out.exists(): print("\n".join(x[:300] for x in text.split("\n") if "rror" in x)[-2500:], flush=True)
        time.sleep(5)
    return json.loads(out.read_text())

# ---------- Running programs ----------
def drop_tests(source):
    """Remove top-level asserts, prints and main blocks that a model adds after its function."""
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Try)
    try:
        tree = ast.parse(source)
        tree.body = [n for n in tree.body if isinstance(n, keep)]
        return ast.unparse(tree)+"\n"
    except (SyntaxError, ValueError, RecursionError): return source

# Second chance for programs without usable output: common imports, and values that JSON cannot hold.
PRELUDE = ("import re, math, heapq, itertools, collections, functools, operator, string, bisect, sys, copy\n"
           "from collections import *\nfrom itertools import *\nfrom functools import reduce\nfrom math import *\nfrom heapq import *\n"
           "from typing import *\nfrom operator import itemgetter\npow = __builtins__['pow'] if isinstance(__builtins__, dict) else __builtins__.pow\n")
SOFT_RUNNER = ANSWER_RUNNER.replace("import sys\n", "import sys\nimport re\nimport types\n", 1).replace(
    "    emit(dumps(", "    if any(isinstance(o, re.Match) for o in outputs):\n        outputs = [bool(o) for o in outputs]\n    emit(dumps(", 1).replace(
    "def normalize(value):\n", "ITERATORS = (map, filter, zip, range, reversed, enumerate, types.GeneratorType, type({}.keys()), type({}.values()), type({}.items()))\ndef normalize(value):\n    if isinstance(value, ITERATORS):\n        value = list(value)\n", 1)
row_calls = {r["task_id"]: calls(r) for r in labelled+test}
seen = {}
def execute(task):
    row, source = task
    row = dict(row, inputs=row_calls[row["task_id"]])
    out = collect_outputs(row, source)
    if out or not source: return out
    payload = json.dumps([PRELUDE+source, row["entry_point"], row["inputs"]], ensure_ascii=True)
    result = run_in_sandbox(["-c", SOFT_RUNNER, payload], deadline_s=3., fuel=2_000_000_000, memory_bytes=256*1024**2, output_bytes=512*1024)
    if result.exit_code != 0 or result.trapped or result.truncated: return []
    try: values = json.loads(result.stdout)
    except (ValueError, RecursionError): return []
    return values if type(values) is list and len(values) == len(row["inputs"]) else []

def add_programs(runs, name, rows, sources):
    todo = {(r["task_id"], s): (r, s) for r, s in zip(rows, sources) if (r["task_id"], s) not in seen}
    with ThreadPool(4) as pool: seen.update(zip(todo, pool.map(execute, todo.values(), chunksize=4)))
    for r, s in zip(rows, sources, strict=True):
        k = r["task_id"]
        item = dict(source=s, outputs=seen[k, s])
        if k in gold: item["ok"] = bool(item["outputs"]) and signature(item["outputs"]) == gold[k]
        runs.setdefault(name, {}).setdefault(k, []).append(item)
gold = {r["task_id"]: signature(execute((r, r["code"]))) for r in labelled}
labelled = [r for r in labelled if gold[r["task_id"]]]  # Reference outputs that JSON cannot hold are not comparable.

# ---------- Prompts ----------
def split_prompt(row):
    text, sig = row["prompt"].split("Implement this Python function:\n")
    return text.strip(), sig.strip()
def shown(row): return "\n".join(row["entry_point"]+re.sub(r",\s*\)$", ")", c) for c in row_calls[row["task_id"]])[:1000]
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
    "mbpp":  lambda r: dict(raw=raw_mbpp(r), stop=["[DONE]", "[BEGIN]", "You are an expert"]),
    "file":  lambda r: dict(raw=raw_file(r), stop=["\n\n\n", "\nprint", "\nassert", "```"]),
}
def program(row, fmt, text):
    if fmt == "chat3": return drop_tests(clean_code(text.split("</think>")[-1], row))
    if fmt == "file": return drop_tests(split_prompt(row)[1]+text.split("```")[0]+"\n")
    return drop_tests(textwrap.dedent(text.replace("```python", "").replace("```", "")).strip()+"\n")

# ---------- Cached samples of V9 and V10 ----------
def load_cache(runs):
    """Match cached texts with their tasks through the saved prompts."""
    owner = {}
    for shots, names in ((3, ("qwen", "coder")), (0, ("qwen0",))):
        for r in labelled+test:
            for n in names: owner[n, chat(r, shots)[1]["content"]] = r
    for path in sorted(CACHE.glob("*_jobs.json")):
        stage, out = path.name[:-10], path.with_name(path.name.replace("_jobs", ""))
        part = stage.split("_")
        if not out.exists() or part[0] not in ("label", "test", "extra2", "extra3", "v10") or part[1] not in ("qwen", "qwen0", "coder"): continue
        made = {}
        for j, t in zip(json.loads(path.read_text())["jobs"], json.loads(out.read_text())["texts"], strict=True):
            c = j["messages"][1]["content"]
            for n in (("qwen", "qwen0") if part[1].startswith("qwen") else ("coder",)):
                if (n, c) in owner: made.setdefault(n, []).append((owner[n, c], t)); break
        for n, pairs in made.items():
            add_programs(runs, n, [r for r, _ in pairs], [program(r, "chat3", t) for r, t in pairs])
            log("loaded", stage, n, len(pairs))

# ---------- Voting ----------
def log_odds(name, runs):
    oks = [np.mean([s["ok"] for s in runs[name][r["task_id"]]]) for r in labelled]
    p = (sum(oks)+1)/(len(oks)+2)
    return max(.05, math.log(p/(1-p)))

def tally(k, runs, weights, top=6):
    """Execution vote. n samples of one prompt count as sqrt(n), at most 2. Shares per model family are kept as features."""
    score, parts, item, total, size = Counter(), {}, {}, 0., Counter()
    for name, table in runs.items():
        family = FAMILY[name]
        for s in table.get(k, []):
            w = weights[name]*min(2., math.sqrt(len(table[k])))/len(table[k])
            total += w; size[family] += w
            if s["outputs"]:
                v = signature(s["outputs"])
                score[v] += w
                parts.setdefault(v, Counter())[family] += w
                old = item.setdefault(v, s)
                if len(s["source"]) < len(old["source"]): item[v] = s
    return [dict(item[v], share=w/total, **{"share_"+f: parts[v][f]/size[f] for f in size}) for v, w in score.most_common(top)]

# ---------- Judges ----------
LETTERS = "ABCDEF"
def differing(row, options):
    return [i for i in range(len(row_calls[row["task_id"]])) if len({repr(signature(o["outputs"][i])) for o in options}) > 1][:3]
def answers(row, options):
    text = ""
    for i in differing(row, options):
        text += "\n"+(row["entry_point"]+row_calls[row["task_id"]][i])[:600]+"\n"
        for letter, o in zip(LETTERS, options): text += f"  {letter}: {json.dumps(o['outputs'][i], ensure_ascii=False)[:300]}\n"
    return text
def judge_wording(row, options):
    text = "".join("### Solved example\n"+r["prompt"].strip()+"\n"+r["test_list"][0]+"\n\n" for r in reversed(neighbours(row, 2)))
    text += "### Task\n"+row["prompt"].strip()+"\n\nCandidate programs disagree on these calls:\n"+answers(row, options)
    text += "\nTuples and sets are displayed as lists. Work out the correct result from the task wording, then choose the candidate that matches it. Finish with one line: Answer: <letter>"
    return [dict(role="system", content="You check program outputs against a task description. Follow the wording literally."), dict(role="user", content=text)]
def judge_author(row, options):
    text = "".join("### Solved example\n"+r["prompt"].strip()+"\n```python\n"+r["code"].strip()[:900]+"\n```\n"+r["test_list"][0]+"\n\n" for r in reversed(neighbours(row, 3)))
    text += "### Task\n"+row["prompt"].strip()+"\n\n"
    for letter, o in zip(LETTERS, options): text += f"Candidate {letter}:\n```python\n{o['source'].strip()[:900]}\n```\n"
    text += "\nThe candidates disagree on these calls:\n"+answers(row, options)
    text += ("\nThe author of these tasks wrote a short reference solution for each one, as in the solved examples. Judge from the task text, the function name, the parameters "
             "and the kind of arguments what the author meant and in which form the result is returned. Which candidate gives the author's results? Finish with one line: Answer: <letter>")
    return [dict(role="system", content="You predict which program agrees with the author's reference solution."), dict(role="user", content=text)]

def add_judges(cases, seeds):
    jobs, place = [], []
    for s in seeds:
        for name, write in (("wording", judge_wording), ("author", judge_author)):
            for row, options in cases:
                order = list(range(len(options)))
                random.Random(f"{row['task_id']}-{s}-{name}").shuffle(order)
                jobs.append(dict(messages=write(row, [options[i] for i in order]), seed=1000*s+9))
                place.append((name, options, order))
    texts = run_worker("v11_judges", jobs, model=QWEN, mode="think", vision=True, temp=.6, max_tokens=2048, length=8192, close="Answer:", template=dict(enable_thinking=True))["texts"]
    for _, options in cases:
        for o in options: o["wording"] = o["author"] = 0.
    for text, (name, options, order) in zip(texts, place, strict=True):
        found = re.findall(r"Answer:[\s*]*([A-F])\b", text.split("</think>")[-1])
        i = LETTERS.index(found[-1]) if found else 9
        if i < len(order): options[order[i]][name] += 1/len(seeds)

def add_likelihood(cases, key, model, **options):
    """Log probability of each candidate output as the right-hand side of an assert, after solved train examples."""
    jobs, place = [], []
    for row, opts in cases:
        text = "".join(f"### Task\n{r['prompt'].strip()}\n### Tests\n"+"\n".join(r["test_list"])+"\n\n" for r in reversed(neighbours(row, 3)))
        text += f"### Task\n{row['prompt'].strip()}\n### Tests\n"
        for i in differing(row, opts):
            args = re.sub(r",\s*\)$", ")", row_calls[row["task_id"]][i])
            for o in opts:
                jobs.append(dict(prefix=text+f"assert {row['entry_point']}{args[:2000]} ==", target=f" {o['outputs'][i]!r}\n"))
                place.append(o)
    total = run_worker("v11_likelihood_"+key, jobs, model=model, mode="score", length=4200, **options)["total"]
    for o, v in zip(place, total, strict=True): o["lik_"+key+"_raw"] = o.get("lik_"+key+"_raw", 0.)+v
    for _, opts in cases:
        best = max(o["lik_"+key+"_raw"] for o in opts)
        for o in opts: o["lik_"+key] = max(-6., o["lik_"+key+"_raw"]-best)/6

# ---------- Ranker ----------
def fit(cases, names):
    """Conditional logit over the candidates of each labelled task, with non-negative weights."""
    data = [(np.array([[o[n] for n in names] for o in opts]), np.array([o["ok"] for o in opts])) for _, opts in cases if any(o["ok"] for o in opts)]
    def loss(w):
        value, grad = .05*w@w, .1*w
        for x, y in data:
            p = np.exp(x@w-(x@w).max()); p /= p.sum()
            value -= math.log(p[y].sum()+1e-12)
            grad = grad+x.T@p-x.T@(p*y/(p[y].sum()+1e-12))
        return value, grad
    return minimize(loss, np.ones(len(names)), jac=True, bounds=[(0, None)]*len(names)).x
def pick(opts, names, w): return max(range(len(opts)), key=lambda i: float(np.dot([opts[i][n] for n in names], w)))
def held_out(known, names):
    """Leave-one-task-out: right picks and mean log probability of a right candidate."""
    hits, logs = 0, []
    for r, t in known:
        w = fit([c for c in known if c[0] is not r], names)
        hits += t[pick(t, names, w)]["ok"]
        if any(o["ok"] for o in t):
            x = np.array([[o[n] for n in names] for o in t])@w
            p = np.exp(x-x.max()); p /= p.sum()
            logs.append(math.log(p[[o["ok"] for o in t]].sum()+1e-9))
    return hits, float(np.mean(logs))

def solve(n=8, settled=.85):
    runs, final = {}, {}
    load_cache(runs)
    def draw(family, model, formats, rows, stage):
        jobs = [dict(FORMATS[f](r), n=n, seed=17) for f in formats for r in rows]
        texts = run_worker(f"v11_{family}_{stage}", jobs, model=model, mode="sample", temp=.7, max_tokens=700, length=4096)["texts"]
        for a, f in enumerate(formats):
            group = texts[a*len(rows):(a+1)*len(rows)]
            add_programs(runs, family+"/"+f, [r for r, ts in zip(rows, group) for _ in ts], [program(r, f, t) for r, ts in zip(rows, group) for t in ts])
    draw("coder", CODER, ["chat3", "mbpp", "file"], labelled+test, "all")
    trial = {}
    for name, model in THIRD.items():
        try: draw(name, model, ["mbpp", "file"], labelled, "label")
        except Exception as e: log(name, "failed:", repr(e)[:200]); continue
        part = {k: v for k, v in runs.items() if FAMILY[k] != "third" or k.startswith(name)}
        w = {k: log_odds(k, part) for k in part}
        tables = [(r, tally(r["task_id"], part, w)) for r in labelled]
        hits, quality = held_out([c for c in tables if len(c[1]) > 1], ["share_qwen", "share_coder", "share_third"])
        trial[name] = quality
        log("third model", name, "vote", sum(bool(t) and t[0]["ok"] for _, t in tables), "any correct", sum(any(o["ok"] for o in t) for _, t in tables), f"held-out {hits} log prob {quality:.3f}")
    third = max(trial, key=trial.get)
    log("third model chosen:", third)
    for k in [k for k in runs if FAMILY[k] == "third" and not k.startswith(third)]: del runs[k]
    draw(third, THIRD[third], ["mbpp", "file"], test, "test")
    weights = {name: log_odds(name, runs) for name in runs}
    log("weights", {k: round(v, 2) for k, v in weights.items()})
    votes = {r["task_id"]: tally(r["task_id"], runs, weights) for r in labelled+test}
    def save(name):
        for r in test: final.setdefault(r["task_id"], [None]*len(r["inputs"]))
        publish(final, name); publish(final, "submission.csv")
    for r in test:
        if votes[r["task_id"]]: final[r["task_id"]] = votes[r["task_id"]][0]["outputs"]
    save("v11_vote.csv")
    log("labelled vote", sum(bool(t := votes[r["task_id"]]) and t[0]["ok"] for r in labelled), "any correct", sum(any(o["ok"] for o in votes[r["task_id"]]) for r in labelled), "of", len(labelled))
    cases = [(r, votes[r["task_id"]]) for r in labelled+test if len(votes[r["task_id"]]) > 1 and votes[r["task_id"]][0]["share"] < settled]
    known = [c for c in cases if c[0]["task_id"] in gold]
    unknown = [c for c in cases if c[0]["task_id"] not in gold]
    calm = [r for r in labelled if votes[r["task_id"]] and votes[r["task_id"]][0]["share"] >= settled]
    log("open tasks: labelled", len(known), "test", len(unknown), "| settled labelled right", sum(votes[r["task_id"]][0]["ok"] for r in calm), "of", len(calm))
    signals = []
    def attempt(label, names, work):
        try: work(); signals.extend(names)
        except Exception as e: log(label, "failed:", repr(e)[:300])
    attempt("judges", ["wording", "author"], lambda: add_judges(cases, (1, 2)))
    attempt("coder likelihood", ["lik_coder"], lambda: add_likelihood(cases, "coder", CODER))
    attempt("third likelihood", ["lik_third"], lambda: add_likelihood(cases, "third", THIRD[third]))
    attempt("qwen likelihood", ["lik_qwen"], lambda: add_likelihood(cases, "qwen", QWEN, vision=True))
    for _, t in cases:
        for o in t:
            o["judge"] = (o.get("wording", 0)+o.get("author", 0))/2
            o["lik"] = float(np.mean([o[s] for s in signals if s.startswith("lik_")] or [0.]))
    (CACHE/"v11_cases.json").write_text(json.dumps([dict(task_id=r["task_id"], options=o) for r, o in cases]))
    log("labelled open tasks", len(known), "solvable", sum(any(o["ok"] for o in t) for _, t in known))
    for s in signals+["judge", "lik", "share_qwen", "share_coder", "share_third"]: log("  single signal", s, sum(t[pick(t, [s], [1.])]["ok"] for _, t in known if s in t[0]))
    families = [s for s in ("share_qwen", "share_coder", "share_third") if s in known[0][1][0]]
    sets = [["share"], ["share", "wording"], ["share", "author"], ["share", "judge"], ["share", "lik"], ["share", "judge", "lik"], [*families, "judge", "lik"], [*families, *signals]]
    results = []
    for names in sets:
        if not all(s in known[0][1][0] for s in names): continue
        hits, quality = held_out(known, names)
        w = fit(known, names)
        for r, t in unknown: final[r["task_id"]] = t[pick(t, names, w)]["outputs"]
        save("v11_"+"_".join(names)+".csv")
        results.append((quality, hits, names))
        log("held-out", hits, f"log prob {quality:.3f}", dict(zip(names, w.round(2).tolist())), "| test answers changed", sum(pick(t, names, w) != 0 for _, t in unknown))
    quality, hits, names = max(results)
    w = fit(known, names)
    for r, t in unknown: final[r["task_id"]] = t[pick(t, names, w)]["outputs"]
    save("submission.csv")
    log("Final signals:", names, "held-out", hits, "of", len(known))
    Path("v11_summary.json").write_text(json.dumps(dict(third=third, weights=weights, results=results, final=names, hours=(time.time()-START)/3600)))
