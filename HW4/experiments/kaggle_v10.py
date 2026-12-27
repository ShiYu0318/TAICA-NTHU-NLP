# V10: more samples, a disagreement judge and test likelihoods on top of the cached V9 samples.
# AI disclosure: written with assistance from Anthropic Claude.
from lib import *
import os, random, signal
import numpy as np
from scipy.optimize import minimize

QWEN = ["Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"]
CODER = ["Qwen/Qwen2.5-Coder-7B-Instruct", "c03e6d358207e414f1eca0bb1891e29f1db0e242"]
SHOTS = dict(qwen=3, qwen3=3, qwen0=0, coder=3)
THINK = dict(model=QWEN, vision=True, think=True, temp=.6, batch=48)
labelled = dev+train
START = time.time()
def log(*a): print(f"[{(time.time()-START)/3600:.2f} h]", *a, flush=True)

def run_worker(name, jobs, limit_hours=5, **options):
    """Generate in a separate process, so GPU memory is released. Finished stages are reused from the cache."""
    out = CACHE/(name+".json")
    if not out.exists():
        spec, path = CACHE/(name+"_jobs.json"), CACHE/(name+".log")
        spec.write_text(json.dumps(dict(jobs=jobs, out=str(out), **options)))
        with path.open("w") as f:
            child = subprocess.Popen([sys.executable, "-u", "gen10.py", str(spec)], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try: child.wait(limit_hours*3600)
            except subprocess.TimeoutExpired: log(name, "stopped after", limit_hours, "hours")
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        text = path.read_text(errors="replace").replace("\r", "\n")
        log(name, *re.findall("TOKENS.*", text))
        if not out.exists(): print("\n".join(x[:300] for x in text.split("\n") if "rror" in x)[-2500:], flush=True)
        time.sleep(5)
    return json.loads(out.read_text())

def drop_tests(source):
    """Remove top-level asserts, prints and main blocks that a model adds after its function."""
    try: tree = ast.parse(source)
    except (SyntaxError, ValueError): return source
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Try)
    tree.body = [n for n in tree.body if isinstance(n, keep)]
    return ast.unparse(tree)+"\n"

# The scorer compares normalised outputs, so labelled answers are compared the same way.
gold = {r["task_id"]: signature(collect_outputs(dict(r, inputs=calls(r)), r["code"])) for r in labelled}
seen = {}
def add_samples(runs, name, rows, texts):
    for r, src in zip(rows, programs(rows, texts), strict=True):
        src, k = drop_tests(src), r["task_id"]
        if (k, src) not in seen: seen[k, src] = collect_outputs(dict(r, inputs=calls(r)), src)
        item = dict(source=src, outputs=seen[k, src])
        if k in gold: item["ok"] = bool(item["outputs"]) and signature(item["outputs"]) == gold[k]
        runs.setdefault(name, {}).setdefault(k, []).append(item)

def load_v9(runs):
    """Match every cached V9 text with its task through the saved prompt."""
    for name, shots in SHOTS.items():
        owner = {chat(r, shots)[1]["content"]: r for r in labelled+test}
        for path in sorted(CACHE.glob(f"*_{name}.json")):
            stage, saved = path.name.split("_")[0], path.with_name(path.stem+"_jobs.json")
            if stage not in ("label", "test", "extra2", "extra3", "extra4"): continue
            texts = json.loads(path.read_text())["texts"]
            if saved.exists(): rows = [owner[j["messages"][1]["content"]] for j in json.loads(saved.read_text())["jobs"]]
            else:
                base = dict(label=labelled, test=test)[stage]
                rows = base*(len(texts)//len(base))
            add_samples(runs, name, rows, texts)
            log("loaded", path.name, len(rows))

def log_odds(oks):
    p = (sum(oks)+1)/(len(oks)+2)
    return max(.05, math.log(p/(1-p)))

def tally(k, runs, weights, top=5):
    """Execution vote. Samples of one model are correlated, so n of them count as sqrt(n), at most 2."""
    score, item, total = Counter(), {}, 0.
    for name, table in runs.items():
        for s in table.get(k, []):
            w = weights[name]*min(2., math.sqrt(len(table[k])))/len(table[k])
            total += w
            if s["outputs"]:
                v = signature(s["outputs"])
                score[v] += w
                item.setdefault(v, s)
    return [dict(item[v], share=w/total) for v, w in score.most_common(top)]

def differing(row, options):
    return [i for i in range(len(row_calls[row["task_id"]])) if len({signature_key(o["outputs"][i]) for o in options}) > 1][:3]
def signature_key(v): return repr(signature(v))
row_calls = {r["task_id"]: calls(r) for r in labelled+test}

LETTERS = "ABCDE"
def judge_chat(row, options):
    args, text = row_calls[row["task_id"]], ""
    for r in reversed(neighbours(row, 2)):
        text += "### Solved example\n"+r["prompt"].strip()+"\n"+r["test_list"][0]+"\n\n"
    text += "### Task\n"+row["prompt"].strip()+"\n\nCandidate programs disagree on these calls:\n"
    for i in differing(row, options):
        text += "\n"+(row["entry_point"]+args[i])[:600]+"\n"
        for letter, o in zip(LETTERS, options):
            text += f"  {letter}: {json.dumps(o['outputs'][i], ensure_ascii=False)[:300]}\n"
    text += "\nTuples and sets are displayed as lists. Work out the correct result from the task wording, then choose the candidate that matches it. Finish with one line: Answer: <letter>"
    return [dict(role="system", content="You check program outputs against a task description. Follow the wording literally."), dict(role="user", content=text)]

def add_judge(cases, seeds):
    jobs, orders = [], []
    for s in seeds:
        for row, options in cases:
            order = list(range(len(options)))
            random.Random(f"{row['task_id']}-{s}").shuffle(order)
            orders.append(order)
            jobs.append(dict(messages=judge_chat(row, [options[i] for i in order]), seed=1000*s+9))
    texts = run_worker("v10_judge", jobs, **THINK, max_tokens=4096, close="Answer:")["texts"]
    for j, (text, order) in enumerate(zip(texts, orders, strict=True)):
        options = cases[j % len(cases)][1]
        found = re.findall(r"Answer:[\s*]*([A-E])\b", text.split("</think>")[-1])
        i = LETTERS.index(found[-1]) if found else 9
        for o in options: o.setdefault("judge", 0.)
        if i < len(order): options[order[i]]["judge"] += 1/len(seeds)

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
    total = run_worker("v10_likelihood_"+key, jobs, model=model, score=True, max_tokens=8, memory=.7, batch=16, **options)["total"]
    for o, v in zip(place, total, strict=True): o[key+"_raw"] = o.get(key+"_raw", 0.)+v
    for _, opts in cases:
        best = max(o[key+"_raw"] for o in opts)
        for o in opts: o[key] = max(-6., o[key+"_raw"]-best)/6

def fit(cases, names):
    """Conditional logit over the candidates of each labelled task, with non-negative weights."""
    data = [(np.array([[o[n] for n in names] for o in opts]), np.array([o["ok"] for o in opts])) for _, opts in cases if any(o["ok"] for o in opts)]
    def loss(w):
        value, grad = .02*w@w, .04*w
        for x, y in data:
            p = np.exp(x@w-(x@w).max()); p /= p.sum()
            value -= math.log(p[y].sum()+1e-12)
            grad = grad+x.T@p-x.T@(p*y/(p[y].sum()+1e-12))
        return value, grad
    return minimize(loss, np.ones(len(names)), jac=True, bounds=[(0, None)]*len(names)).x

def pick(opts, names, w):
    return max(range(len(opts)), key=lambda i: float(np.dot([opts[i][n] for n in names], w)))

def solve():
    runs, final = {}, {}
    load_v9(runs)
    weights = {n: log_odds([s["ok"] for k in gold for s in runs[n][k]]) for n in runs}
    log("weights", {n: round(w, 2) for n, w in weights.items()})
    def table(rows): return {r["task_id"]: tally(r["task_id"], runs, weights) for r in rows}
    def report(name):
        known, votes = table(labelled), table(test)
        for r in test: final[r["task_id"]] = votes[r["task_id"]][0]["outputs"] if votes[r["task_id"]] else [None]*len(r["inputs"])
        publish(final, name); publish(final, "submission.csv")
        log(name, "labelled vote", sum(bool(t) and t[0]["ok"] for t in known.values()), "any correct", sum(any(o["ok"] for o in t) for t in known.values()), "of", len(labelled),
            "| test disagreements", sum(len(t) != 1 for t in votes.values()))
    report("v10_cached.csv")
    votes = table(labelled+test)
    rows = [r for r in labelled+test if len(votes[r["task_id"]]) != 1]
    log("open tasks", len(rows))
    def more(stage, plan, **options):
        """plan: (setting, seeds). All settings of one stage share a checkpoint."""
        todo = [(n, r, s) for n, seeds in plan for s in seeds for r in rows]
        try: texts = run_worker(stage, [dict(messages=chat(r, SHOTS[n]), seed=1000*s+7) for n, r, s in todo], **options)["texts"]
        except Exception as e: return log(stage, "failed:", repr(e)[:200])
        for n, _ in plan: add_samples(runs, n, [r for m, r, _ in todo if m == n], [t for (m, _, _), t in zip(todo, texts) if m == n])
        report(stage+".csv")
    more("v10_coder", [("coder", range(11, 19))], model=CODER, think=False, switch=False, temp=.8, max_tokens=900, batch=128)
    more("v10_qwen", [("qwen0", (11, 12, 13)), ("qwen", (11, 12))], **THINK, max_tokens=8192, close="```python\n")
    votes = table(labelled+test)
    cases = [(r, votes[r["task_id"]]) for r in rows if len(votes[r["task_id"]]) > 1]
    signals = ["share"]
    try: add_likelihood(cases, "coder", CODER); signals.append("coder")
    except Exception as e: log("coder likelihood failed:", repr(e)[:200])
    try: add_likelihood(cases, "qwen", QWEN, vision=True); signals.append("qwen")
    except Exception as e: log("qwen likelihood failed:", repr(e)[:200])
    try: add_judge(cases, (1, 2, 3)); signals.insert(1, "judge")
    except Exception as e: log("judge failed:", repr(e)[:200])
    known = [c for c in cases if c[0]["task_id"] in gold]
    unknown = [c for c in cases if c[0]["task_id"] not in gold]
    (CACHE/"v10_cases.json").write_text(json.dumps([dict(task_id=r["task_id"], options=o) for r, o in cases]))
    log("labelled disagreements", len(known), "solvable", sum(any(o["ok"] for o in t) for _, t in known))
    for n in signals: log("  best single signal", n, sum(t[pick(t, [n], [1.])]["ok"] for _, t in known))
    sets = [["share"]]+([["share", "judge"]] if "judge" in signals else [])+[["share", n] for n in signals if n in ("coder", "qwen")]+[["share", "judge", n] for n in signals if n in ("coder", "qwen") and "judge" in signals]+[signals]
    score = {}
    for names in sets:
        held = sum(t[pick(t, names, fit([c for c in known if c[0] is not r], names))]["ok"] for r, t in known)
        score[tuple(names)] = held
        w = fit(known, names)
        for r, t in unknown: final[r["task_id"]] = t[pick(t, names, w)]["outputs"]
        publish(final, "v10_"+"_".join(names)+".csv")
        log("held-out correct", names, held, "| weights", dict(zip(names, w.round(2).tolist())), "| test answers changed", sum(pick(t, names, w) != 0 for _, t in unknown))
    base = score[("share",)]
    best = max(score, key=lambda n: (score[n], -len(n)))
    if score[best] < base+2: best = ("share",)  # Too small to separate from chance.
    w = fit(known, list(best))
    for r, t in unknown: final[r["task_id"]] = t[pick(t, list(best), w)]["outputs"]
    publish(final, "submission.csv")
    log("Final signals:", best)
    Path("v10_summary.json").write_text(json.dumps(dict(weights=weights, held_out={"+".join(k): v for k, v in score.items()}, final=best, hours=(time.time()-START)/3600)))
