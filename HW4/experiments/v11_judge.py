# AI disclosure: written with assistance from Claude and OpenAI Codex.
# Judges for V11 on Apple silicon. Candidates, vote shares and test likelihoods come from the Kaggle run (V11a/V11b).
# Every batch of 24 answers is saved, and every full pass updates the ranker, so an interruption loses one batch at most.
exec(open("experiments/v5.py").read().split("\ndef main(a):\n")[0])
import random
import numpy as np
KERNEL = "shiyu0318/notebookce284d6a37"
SOURCE = CACHE/"v11b"
JUDGE = dict(model=THINKER, temp=.6, max_tokens=3072, batch=8, chunk=24)
LETTERS = "ABCDEF"
rows = {r["task_id"]: r for r in train+dev+test}

def signature(v):
    """Vote key with a small float tolerance."""
    if isinstance(v, float): return int(v) if v.is_integer() and abs(v) < 1e15 else float(f"{v:.8g}")
    if isinstance(v, list): return tuple(map(signature, v))
    if isinstance(v, dict): return ("dict", tuple((k, signature(v[k])) for k in sorted(v)))
    return ("bool", v) if isinstance(v, bool) else v
def differing(row, options):
    return [i for i in range(len(calls(row))) if len({repr(signature(o["outputs"][i])) for o in options}) > 1][:3]
def answers(row, options):
    text = ""
    for i in differing(row, options):
        text += "\n"+(row["entry_point"]+calls(row)[i])[:600]+"\n"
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
JUDGES = dict(wording=judge_wording, author=judge_author)

def judge(cases, name, seed):
    """Index of the chosen option per case, or None. Option order is shuffled per seed."""
    picks = []
    for start in range(0, len(cases), JUDGE["chunk"]):
        group = cases[start:start+JUDGE["chunk"]]
        orders, chats = [], []
        for row, options in group:
            order = list(range(len(options)))
            random.Random(f"{row['task_id']}-{seed}-{name}").shuffle(order)
            orders.append(order)
            chats.append(JUDGES[name](row, [options[i] for i in order]))
        key = hashlib.sha256(json.dumps(["v11j", JUDGE, chats, seed, start]).encode()).hexdigest()
        path = CACHE/("v5_"+key+".json")
        if not path.exists():
            model, tok = use(JUDGE["model"])
            t0 = time.time()
            mx.random.seed(seed*1000+start)
            prompts = [tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False) for m in chats]
            opts = dict(sampler=make_sampler(temp=JUDGE["temp"], top_p=.95, top_k=20),
                        completion_batch_size=JUDGE["batch"], prefill_batch_size=min(4, JUDGE["batch"]))
            res = batch_generate(model, tok, prompts, max_tokens=JUDGE["max_tokens"], return_token_ids=True, **opts)
            raw = list(res.texts)
            cut = [i for i, s in enumerate(raw) if "</think>" not in s]
            if cut:
                close = tok.encode("\n</think>\n\nAnswer:", add_special_tokens=False)
                more = batch_generate(model, tok, [prompts[i]+res.token_ids[i]+close for i in cut], max_tokens=4, **opts)
                for i, s in zip(cut, more.texts): raw[i] += "</think>\n\nAnswer:"+s
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(raw)); tmp.replace(path)
            print(f"[{time.strftime('%H:%M')}] {name}#{seed} {start+len(group)}/{len(cases)} {time.time()-t0:.0f}s cut={len(cut)}", flush=True)
            mx.clear_cache()
        for s, order in zip(json.loads(path.read_text()), orders, strict=True):
            found = re.findall(r"Answer:[\s*]*([A-F])\b", s.split("</think>")[-1])
            i = LETTERS.index(found[-1]) if found else 9
            picks.append(order[i] if i < len(order) else None)
    return picks

def fit(cases, names):
    """Conditional logit over each labelled task's candidates, non-negative weights, projected gradient descent."""
    data = [(np.array([[o[n] for n in names] for o in opts], float), np.array([o["ok"] for o in opts])) for _, opts in cases if any(o["ok"] for o in opts)]
    w = np.ones(len(names))
    for _ in range(600):
        grad, hess = .1*w, .1*np.eye(len(w))
        for x, y in data:
            p = np.exp(x@w-(x@w).max()); p /= p.sum()
            q = p*y/(p[y].sum()+1e-12)
            grad = grad+x.T@(p-q)
            hess += (x*p[:, None]).T@x-np.outer(x.T@p, x.T@p)
        new = np.maximum(0, w-grad/np.linalg.eigvalsh(hess)[-1])
        if np.abs(new-w).max() < 1e-5: break
        w = new
    return w
def pick(opts, names, w): return max(range(len(opts)), key=lambda i: float(np.dot([opts[i][n] for n in names], w)))

def main(a):
    find = lambda name: next(SOURCE.rglob(name), None) if SOURCE.exists() else None
    if not (find("*v11_cases.json") and find("v11_vote.csv")):
        SOURCE.mkdir(exist_ok=True)
        subprocess.run(["kaggle", "kernels", "output", KERNEL, "-p", str(SOURCE)], check=True)
    cases = [(rows[c["task_id"]], c["options"]) for c in json.loads(find("*v11_cases.json").read_text())]
    with find("v11_vote.csv").open(encoding="utf-8") as f: base = {r["task_id"]: json.loads(r["outputs"]) for r in csv.DictReader(f)}
    known = [c for c in cases if "test_list" in c[0]]
    unknown = [c for c in cases if "test_list" not in c[0]]
    print(len(known), "labelled and", len(unknown), "test tasks |", sum(any(o["ok"] for o in t) for _, t in known), "labelled solvable", flush=True)
    done = {n: [] for n in JUDGES}
    comp = "nthu-nlp-2026-assignment-4-code-generation"
    history = []
    for number, (seed, name) in enumerate([(s, n) for s in range(1, a.votes+1) for n in JUDGES], 1):
        done[name].append(judge(cases, name, seed))
        for i, (_, t) in enumerate(cases):
            for j, o in enumerate(t):
                for n, runs in done.items(): o[n] = sum(r[i] == j for r in runs)/max(1, len(runs))
                o["judge"] = float(np.mean([o[n] for n, runs in done.items() if runs]))
        single = {s: sum(t[pick(t, [s], [1.])]["ok"] for _, t in known) for s in ("share", "wording", "author", "judge", "lik")}
        line = dict(passes=number, single=single, held_out={})
        for names in (["share"], ["share", "judge"], ["share", "judge", "lik"]):
            hits = sum(t[pick(t, names, fit([c for c in known if c[0] is not r], names))]["ok"] for r, t in known)
            w = fit(known, names)
            final = dict(base, **{r["task_id"]: t[pick(t, names, w)]["outputs"] for r, t in unknown})
            publish(final, CACHE/("v11j_"+"_".join(names)+".csv"))
            line["held_out"]["+".join(names)] = [hits, w.round(2).tolist(), sum(pick(t, names, w) != 0 for _, t in unknown)]
        history.append(line)
        print(json.dumps(line), flush=True)
        (CACHE/"v11j_history.json").write_text(json.dumps(history))
        if a.submit and number in (2, 2*a.votes):  # The combination share+judge+lik was fixed before this run.
            subprocess.run(["kaggle", "competitions", "submit", comp, "-f", str(CACHE/"v11j_share_judge_lik.csv"), "-m",
                            f"V11 varied candidates with two judges, pass {number}", "--wait", "120", "--poll-interval", "5"])
    (CACHE/"v11j_picks.json").write_text(json.dumps({n: [[c[0]["task_id"], [r[i] for r in runs]] for i, c in enumerate(cases)] for n, runs in done.items()}))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--votes", type=int, default=2)
    p.add_argument("--submit", action="store_true")
    main(p.parse_args())
