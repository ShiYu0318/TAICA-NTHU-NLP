# AI disclosure: written with assistance from Claude and OpenAI Codex.
# Fully automatic pipeline: every task gets the same instructions. There are no
# per-task cues, and candidates are chosen by executed-output voting only.
import argparse, ast, gc, math, subprocess, sys, time
exec(open("experiments/solver.py").read().split("import mlx.core as mx")[0])
exec(open("experiments/export.py").read())
import mlx.core as mx
from mlx_lm import load, batch_generate
from mlx_lm.sample_utils import make_sampler
from huggingface_hub import snapshot_download
mx.set_cache_limit(1024**3)

THINKER = ("mlx-community/Qwen3.5-9B-4bit", "8b2b98c00a6b4d291155e4890773ca8f769aee53")
CODER = ("mlx-community/Qwen2.5-Coder-7B-Instruct-4bit", "019cc73c45c770444708a6dd8690c66243cc5c80")
RULES = ("Solve the task with one general Python function using the exact signature. Follow the task wording "
         "literally for return type, ordering, ties and boundaries, even if the function name suggests otherwise. "
         "When the wording leaves the return format open, follow the conventions in the solved examples. "
         "Finish with a single ```python block holding only the function and its standard-library imports.")

def words(row):
    return set(re.findall("[a-z0-9]+", row["prompt"].lower()))
DF = Counter(t for r in train for t in words(r))
def neighbours(row, k):
    query = words(row)
    def score(r):
        w = words(r)
        return sum(math.log((1+len(train))/(1+DF[t]))**2 for t in sorted(w & query))/math.sqrt(len(w))
    pool = [r for r in train if r["task_id"] != row["task_id"]]
    return sorted(pool, key=score, reverse=True)[:k]

def calls(row):
    """Argument tuples only. For labelled tasks the expected values are dropped."""
    if "inputs" in row:
        return row["inputs"]
    out = []
    for t in row["test_list"]:
        for node in ast.walk(ast.parse(t)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == row["entry_point"]:
                out.append("("+"".join(ast.unparse(a)+"," for a in node.args)+")")
                break
    return out

def chat(row, shots):
    text = ""
    for r in reversed(neighbours(row, shots)):
        text += "### Solved example\n"+r["prompt"].strip()+"\n```python\n"+r["code"].strip()+"\n```\n"+r["test_list"][0]+"\n\n"
    shown = "\n".join(row["entry_point"]+c for c in calls(row))[:1200]
    text += "### Task\n"+row["prompt"].strip()+"\n\nIt will be called like this:\n"+shown
    return [dict(role="system", content=RULES), dict(role="user", content=text)]

CONFIGS = {
    "coder_shots": dict(model=CODER, think=False, shots=3, temp=.6, max_tokens=700, batch=16, chunk=64),
    "think_shots": dict(model=THINKER, think=True, shots=3, temp=.6, max_tokens=6144, batch=8, chunk=24),
    "think_plain": dict(model=THINKER, think=True, shots=0, temp=.6, max_tokens=6144, batch=8, chunk=24),
}
loaded = [None, None, None]
def use(spec):
    if loaded[0] != spec:
        loaded[:] = [None, None, None]
        gc.collect(); mx.clear_cache()
        loaded[:] = [spec, *load(snapshot_download(spec[0], revision=spec[1]))]
    return loaded[1:]

def sample(name, rows, seed, tag):
    """Generate one program per row. Finished chunks are cached, so a rerun resumes."""
    c = CONFIGS[name]
    answers = []
    for start in range(0, len(rows), c["chunk"]):
        group = rows[start:start+c["chunk"]]
        chats = [chat(r, c["shots"]) for r in group]
        key = hashlib.sha256(json.dumps(["v5", name, c, chats, seed, start]).encode()).hexdigest()
        path = CACHE/("v5_"+key+".json")
        if not path.exists():
            model, tok = use(c["model"])
            t0 = time.time()
            mx.random.seed(seed*1000+start)
            extra = dict(enable_thinking=True) if c["think"] else {}
            prompts = [tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, **extra),
                                  add_special_tokens=False) for m in chats]
            opts = dict(sampler=make_sampler(temp=c["temp"], top_p=.95, top_k=20),
                        completion_batch_size=c["batch"], prefill_batch_size=min(4, c["batch"]))
            res = batch_generate(model, tok, prompts, max_tokens=c["max_tokens"], return_token_ids=True, **opts)
            raw, n = list(res.texts), sum(map(len, res.token_ids))
            cut = [i for i, s in enumerate(raw) if c["think"] and "</think>" not in s]
            if cut:  # Out of budget: close the reasoning and ask for the answer directly.
                close = tok.encode("\n</think>\n\n```python\n", add_special_tokens=False)
                more = batch_generate(model, tok, [prompts[i]+res.token_ids[i]+close for i in cut], max_tokens=700, **opts)
                for i, s in zip(cut, more.texts):
                    raw[i] += "</think>\n```python\n"+s
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(raw)); tmp.replace(path)
            dt = time.time()-t0
            print(f"[{time.strftime('%H:%M')}] {tag} {start+len(group)}/{len(rows)} {n/dt:.0f} tok/s {dt:.0f}s cut={len(cut)}", flush=True)
            mx.clear_cache()
        answers += [clean_code(s.split("</think>")[-1], r) for s, r in zip(json.loads(path.read_text()), group, strict=True)]
    return answers

def calibrate(name, rows):
    ok = [passes(r, s) for r, s in zip(rows, sample(name, rows, 1, "calibrate "+name), strict=True)]
    p = (sum(ok)+1)/(len(ok)+2)
    print(f"{name}: {sum(ok)}/{len(ok)} labelled tasks, dev {sum(ok[:len(dev)])}/{len(dev)}", flush=True)
    return dict(passed=ok, weight=max(.05, math.log(p/(1-p))))

def vote(runs, weights):
    """Each configuration spreads its log-odds weight over its own samples, then equal output vectors pool."""
    chosen, report = {}, {}
    for r in test:
        k, score, item = r["task_id"], Counter(), {}
        for name, samples in runs.items():
            valid = [s[k] for s in samples if s[k]["outputs"]]
            for s in valid:
                v = canonical(s["outputs"])
                score[v] += weights[name]/len(samples)
                item.setdefault(v, s)
        if score:
            best, top = score.most_common(1)[0]
            chosen[k] = item[best]
            report[k] = dict(share=top/sum(score.values()), clusters=len(score))
    return chosen, report

def main(a):
    began = time.time()
    labelled = dev+train[:a.calibration]
    weights, runs = {}, {}
    schedule = [("coder_shots", s) for s in range(1, 6)]+[("think_shots", 1), ("think_plain", 1)]
    schedule += [(n, s) for s in range(2, 6) for n in ("think_shots", "think_plain")]
    longest = 0
    for name, seed in schedule:
        # Start another reasoning round only if one of the usual length still fits.
        if name.startswith("think") and (time.time()-began+longest)/3600 > a.hours:
            print("Time budget reached before", name, seed); break
        t0 = time.time()
        if name not in weights:
            weights[name] = calibrate(name, labelled)
        rows = test[:a.limit] if a.limit else test
        sources = sample(name, rows, seed, f"{name}#{seed}")
        run = {r["task_id"]: dict(source=s, outputs=collect_outputs(r, s)) for r, s in zip(rows, sources, strict=True)}
        print(f"{name}#{seed} ran {sum(bool(x['outputs']) for x in run.values())}/{len(rows)}", flush=True)
        runs.setdefault(name, []).append(run)
        if name.startswith("think"): longest = max(longest, time.time()-t0)
        (CACHE/"v5_runs.json").write_text(json.dumps(dict(calibration=weights, runs=runs)))
        if a.limit: continue
        chosen, report = vote(runs, {n: w["weight"] for n, w in weights.items()})
        missing = [k for k in ids if k not in chosen]
        predictions = {k: chosen[k]["outputs"] if k in chosen else [None]*len(lookup[k]["inputs"]) for k in ids}
        publish(predictions, CACHE/"v5.csv")
        (CACHE/"v5_votes.json").write_text(json.dumps(report))
        print("No runnable candidate:", len(missing), "| vote share below 0.6:", sum(x["share"] < .6 for x in report.values()), flush=True)
    (CACHE/"v5_done.json").write_text(json.dumps(dict(rounds={n: len(r) for n, r in runs.items()}, hours=(time.time()-began)/3600)))
    if a.submit and runs.get("think_shots"):
        comp = "nthu-nlp-2026-assignment-4-code-generation"
        for cmd in (["submit", comp, "-f", str(CACHE/"v5.csv"), "-m", "V5 automatic reasoning and sampling vote", "--wait", "120", "--poll-interval", "5"],
                    ["submissions", comp], ["submission-limits", comp]):
            subprocess.run(["kaggle", "competitions", *cmd])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=8)
    p.add_argument("--calibration", type=int, default=40)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--submit", action="store_true")
    main(p.parse_args())
