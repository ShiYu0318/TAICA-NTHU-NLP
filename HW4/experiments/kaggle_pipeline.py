# Selection, adaptive voting and judge. AI disclosure: written with assistance from Anthropic Claude.
from lib import *
import os, random, signal

def run_worker(name, jobs, model, limit_hours=4, **options):
    """Generate in a separate process, so GPU memory is released between models. Finished stages are reused."""
    out = CACHE/(name+".json")
    if not out.exists():
        spec, log = CACHE/(name+"_jobs.json"), CACHE/(name+".log")
        spec.write_text(json.dumps(dict(model=model, jobs=jobs, out=str(out), **options)))
        t0 = time.time()
        with log.open("w") as f:
            child = subprocess.Popen([sys.executable, "-u", "gen.py", str(spec)], stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
            try: child.wait(limit_hours*3600)
            except subprocess.TimeoutExpired: print(name, "stopped after", limit_hours, "hours", flush=True)
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        text = log.read_text(errors="replace").replace("\r", "\n")
        print(name, "minutes", round((time.time()-t0)/60, 1), *re.findall("TOKENS.*", text), flush=True)
        if not out.exists(): print("\n".join(x[:300] for x in text.split("\n") if "rror" in x)[-2500:], flush=True)
        time.sleep(5)
    return json.loads(out.read_text())

QWEN = ["Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"]
MIMO = ["XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B", "4ebd5043501b335f24e4968767f3995ab43e60a4"]
R1 = ["deepseek-ai/DeepSeek-R1-0528-Qwen3-8B", "6e8885a6ff5c1dc5201574c8fd700323f23c25fa"]
CODER = ["Qwen/Qwen2.5-Coder-7B-Instruct", "c03e6d358207e414f1eca0bb1891e29f1db0e242"]
THINK = dict(think=True, temp=.6, max_tokens=8192, batch=48)
# Each entry is one checkpoint with one prompt setting. At most three different checkpoints are used.
MODELS = {
    "qwen":  dict(THINK, model=QWEN, vision=True, shots=3),
    "qwen0": dict(THINK, model=QWEN, vision=True, shots=0),
    "mimo":  dict(THINK, model=MIMO, vision=True, shots=3),
    "r1":    dict(THINK, model=R1, switch=False, shots=3),
    "coder": dict(model=CODER, think=False, temp=.6, max_tokens=900, switch=False, batch=128, shots=3),
}
labelled = dev+train
START = time.time()
PACE = {}  # minutes per job, measured
def hours_used():
    return (time.time()-START)/3600

def generate(name, rows, seeds, tag):
    """Returns one run per seed: task id -> source and outputs (plus the label check on labelled tasks)."""
    jobs = [dict(messages=chat(r, MODELS[name]["shots"]), seed=1000*s+7) for s in seeds for r in rows]
    t0 = time.time()
    out = run_worker(f"{tag}_{name}", jobs, **MODELS[name])
    PACE[name] = max(PACE.get(name, 0), (time.time()-t0)/60/len(jobs))
    runs = []
    for i, s in enumerate(seeds):
        texts = out["texts"][i*len(rows):(i+1)*len(rows)]
        run = {}
        for r, src in zip(rows, programs(rows, texts), strict=True):
            item = dict(source=src, outputs=collect_outputs(dict(r, inputs=calls(r)), src))
            if "test_list" in r: item["ok"] = passes(r, src)
            run[r["task_id"]] = item
        runs.append(run)
    print(f"{tag} {name}: ran {sum(bool(x['outputs']) for run in runs for x in run.values())}/{len(jobs)}, cut {len(out['cut'])}, mean tokens {sum(out['tokens'])/len(jobs):.0f}", flush=True)
    return runs

def log_odds(oks):
    p = (sum(oks)+1)/(len(oks)+2)
    return max(.05, math.log(p/(1-p)))

def tally(k, runs, weights):
    """Execution vote. Samples of one model are correlated, so n of them count as sqrt(n)."""
    score, item, total = Counter(), {}, 0.
    for name, samples in runs.items():
        seen = [s[k] for s in samples if k in s]
        for s in seen:
            w = weights[name]/math.sqrt(len(seen))
            total += w
            if s["outputs"]:
                v = signature(s["outputs"])
                score[v] += w
                item.setdefault(v, s)
    ranked = [dict(item[v], share=w/total) for v, w in score.most_common(4)]
    return ranked

def vote_accuracy(rows, runs, weights):
    return sum(bool(t) and t[0]["ok"] for t in (tally(r["task_id"], runs, weights) for r in rows))

LETTERS = "ABCD"
def judge_chat(row, options):
    args = calls(row)
    differ = [i for i in range(len(args)) if len({json.dumps(o["outputs"][i], sort_keys=True) for o in options}) > 1][:3]
    text = ""
    for r in reversed(neighbours(row, 2)):
        text += "### Solved example\n"+r["prompt"].strip()+"\n"+r["test_list"][0]+"\n\n"
    text += "### Task\n"+row["prompt"].strip()+"\n\nCandidate programs disagree on these calls:\n"
    for i in differ:
        text += "\n"+(row["entry_point"]+args[i])[:600]+"\n"
        for letter, o in zip(LETTERS, options):
            text += f"  {letter}: {json.dumps(o['outputs'][i], ensure_ascii=False)[:300]}\n"
    text += "\nTuples and sets are displayed as lists. Work out the correct result from the task wording, then choose the candidate that matches it. Finish with one line: Answer: <letter>"
    return [dict(role="system", content="You check program outputs against a task description. Follow the wording literally."), dict(role="user", content=text)]

def judge(name, cases, seeds, tag):
    """cases: (row, options). Option order is shuffled per seed. Returns the picked option indices for each case."""
    jobs, orders = [], []
    for s in seeds:
        for row, options in cases:
            order = list(range(len(options)))
            random.Random(f"{row['task_id']}-{s}").shuffle(order)
            orders.append(order)
            jobs.append(dict(messages=judge_chat(row, [options[i] for i in order]), seed=1000*s+9))
    out = run_worker(f"{tag}_{name}", jobs, **dict(MODELS[name], close="\n</think>\n\nAnswer:", fence=False))
    picks = [[] for _ in cases]
    for j, (text, order) in enumerate(zip(out["texts"], orders, strict=True)):
        found = re.findall(r"Answer:[\s*]*([A-D])\b", text.split("</think>")[-1])
        i = LETTERS.index(found[-1]) if found else 9
        if i < len(order): picks[j % len(cases)].append(order[i])
    return picks

def decide(options, picks, alpha):
    return max(range(len(options)), key=lambda i: options[i]["share"]+alpha*(picks.count(i)/len(picks) if picks else 0))

def select_models():
    """Greedy selection on labelled tasks. A new checkpoint may tie the current vote, another prompt must improve it."""
    known, weights = {}, {}
    for name, m in MODELS.items():
        try:
            known[name] = generate(name, labelled, [1] if m["think"] else [1, 2, 3], "label")
        except Exception as e:
            print(name, "skipped:", repr(e)[:200], flush=True)
            continue
        oks = [x["ok"] for run in known[name] for x in run.values()]
        weights[name] = log_odds(oks)
        print(f"  {name}: {sum(oks)/len(oks):.3f} on {len(labelled)} labelled tasks, hours {hours_used():.2f}", flush=True)
    chosen = [max(weights, key=weights.get)]
    best = vote_accuracy(labelled, {k: known[k] for k in chosen}, weights)
    while len(chosen) < 4:
        used = {MODELS[k]["model"][0] for k in chosen}
        score = {}
        for n in known:
            new = MODELS[n]["model"][0] not in used
            if n in chosen or (new and len(used) == 3): continue
            v = vote_accuracy(labelled, {k: known[k] for k in chosen+[n]}, weights)
            if v > best or (new and v == best): score[n] = v
        if not score: break
        n = max(score, key=lambda k: (score[k], weights[k]))
        chosen.append(n); best = score[n]
        print("  vote", chosen, best, "of", len(labelled), score, flush=True)
    print("Chosen:", chosen, flush=True)
    return chosen, known, weights

def tune_judge(name, chosen, known, weights, seeds=(1, 2)):
    cases = [(r, o) for r in labelled if len(o := tally(r["task_id"], {k: known[k] for k in chosen}, weights)) > 1]
    picks = judge(name, cases, seeds, "label_judge")
    grid = {a: sum(o[decide(o, p, a)]["ok"] for (_, o), p in zip(cases, picks)) for a in (0., .25, .5, 1., 2., 10.)}
    best = max(grid.values())
    alpha = min(a for a, n in grid.items() if n == best) if best-grid[0.] >= 2 else 0.
    print(f"Judge on {len(cases)} labelled disagreements: {grid} -> weight {alpha}", flush=True)
    return alpha

def solve(hours, extra=(2, 3, 4)):
    """hours: stop starting new work when the estimated finish passes this limit. Kaggle ends a session at 12 hours."""
    chosen, known, weights = select_models()
    thinkers = [n for n in chosen if MODELS[n]["think"]]
    runs, final, table = {}, {}, {}
    def save(name):
        for r in test:
            t = table[r["task_id"]] = tally(r["task_id"], runs, weights)
            final[r["task_id"]] = t[0]["outputs"] if t else [None]*len(r["inputs"])
        publish(final, name)
        publish(final, "submission.csv")
        print("vote share below 0.6:", sum(not t or t[0]["share"] < .6 for t in table.values()), "| no candidate:", sum(not t for t in table.values()), "| hours", round(hours_used(), 2), flush=True)
    def fits(name, jobs):
        ok = hours_used()+PACE[name]*jobs/60 < hours
        if not ok: print("Skipping", name, "for time:", round(PACE[name]*jobs/60, 1), "hours needed", flush=True)
        return ok
    for n in chosen:
        seeds = [1] if MODELS[n]["think"] else [1, 2, 3]
        if fits(n, len(seeds)*len(test)):
            try: runs[n] = generate(n, test, seeds, "test")
            except Exception as e: print(n, "failed on test:", repr(e)[:200], flush=True); continue
            save("vote1.csv")
    def open_tasks(limit):
        return [r for r in test if not table[r["task_id"]] or table[r["task_id"]][0]["share"] < limit]
    print("Tasks with any disagreement:", len(open_tasks(.999)), flush=True)
    for s in extra:
        for n in list(runs):
            rows = open_tasks(.999 if s == extra[0] else .8)
            if rows and fits(n, len(rows)):
                try: runs[n] += generate(n, rows, [s], f"extra{s}")
                except Exception as e: print(n, "failed on extra samples:", repr(e)[:200], flush=True)
        save(f"vote{s}.csv")
    alpha = changed = 0
    if thinkers and hours_used() < hours-1.5:
        try: alpha = tune_judge(thinkers[0], chosen, known, weights, (1,))
        except Exception as e: print("judge skipped:", repr(e)[:200], flush=True)
    if alpha:
        cases = [(r, table[r["task_id"]]) for r in open_tasks(.8) if len(table[r["task_id"]]) > 1]
        for (r, o), p in zip(cases, judge(thinkers[0], cases, (1, 2), "test_judge")):
            i = decide(o, p, alpha)
            changed += i != 0
            final[r["task_id"]] = o[i]["outputs"]
        print(f"Judge changed {changed} of {len(cases)} open tasks", flush=True)
        publish(final, "submission.csv")
    Path("summary.json").write_text(json.dumps(dict(chosen=chosen, weights=weights, alpha=alpha, changed=changed, pace=PACE, hours=hours_used())))
