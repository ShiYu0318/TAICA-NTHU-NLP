# AI disclosure: written with assistance from Claude and OpenAI Codex.
# Disagreement judge on top of V7. The 9B model sees the task and the differing outputs of competing programs,
# then names the output that fits. Its influence is tuned on labelled train/dev tasks and can be zero.
exec(open("experiments/v7.py").read().split("\ndef main(a):\n")[0])
import random
JUDGE = dict(model=THINKER, temp=.6, max_tokens=3072, batch=8, chunk=24)
LETTERS = "ABCD"

def rivals(k, runs, weights):
    """Up to four distinct output vectors with their normalised vote scores."""
    score, item = Counter(), {}
    for name, samples in runs.items():
        seen = [s[k] for s in samples if k in s]
        for s in seen:
            if s["outputs"]:
                v = signature(s["outputs"])
                score[v] += weights[FAMILY.get(name, name)]/math.sqrt(len(seen))
                item.setdefault(v, s)
    total = sum(score.values())
    return [dict(item[v], vote=w/total) for v, w in score.most_common(4)]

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

def judge(cases, seed, tag):
    """cases: (row, options). Returns the index of the chosen option, or None. Option order is shuffled per seed."""
    picks = []
    for start in range(0, len(cases), JUDGE["chunk"]):
        group = cases[start:start+JUDGE["chunk"]]
        orders, chats = [], []
        for row, options in group:
            order = list(range(len(options)))
            random.Random(f"{row['task_id']}-{seed}").shuffle(order)
            orders.append(order)
            chats.append(judge_chat(row, [options[i] for i in order]))
        key = hashlib.sha256(json.dumps(["v8", JUDGE, chats, seed, start]).encode()).hexdigest()
        path = CACHE/("v5_"+key+".json")
        if not path.exists():
            model, tok = use(JUDGE["model"])
            t0 = time.time()
            mx.random.seed(seed*1000+start)
            prompts = [tok.encode(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=True),
                                  add_special_tokens=False) for m in chats]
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
            print(f"[{time.strftime('%H:%M')}] {tag}#{seed} {start+len(group)}/{len(cases)} {time.time()-t0:.0f}s cut={len(cut)}", flush=True)
            mx.clear_cache()
        for s, order in zip(json.loads(path.read_text()), orders, strict=True):
            found = re.findall(r"Answer:[\s*]*([A-D])\b", s.split("</think>")[-1])
            i = LETTERS.index(found[-1]) if found else 9
            picks.append(order[i] if i < len(order) else None)
    return picks

def decide(options, picks, alpha):
    share = [sum(p == i for p in picks)/max(1, len(picks)) for i in range(len(options))]
    return max(range(len(options)), key=lambda i: options[i]["vote"]+alpha*share[i])

def main(a):
    began = time.time()
    saved = json.loads((CACHE/"v7_runs.json").read_text())
    runs, weights = saved["runs"], saved["weights"]
    third = json.loads((CACHE/"v7_selection.json").read_text())["chosen"]
    # Tune on labelled tasks, reusing the cached V7 selection samples.
    labelled = dev+train[:a.calibration]
    names = ["coder_shots", "direct_shots"]+([third] if third else [])
    known = {n: [label_run(n, s, labelled) for s in (1, 2)] for n in names}
    options = {r["task_id"]: rivals(r["task_id"], known, weights) for r in labelled}
    cases = [(r, options[r["task_id"]]) for r in labelled if len(options[r["task_id"]]) > 1]
    print("Labelled disagreements:", len(cases), "| solvable:", sum(any(o["ok"] for o in c[1]) for c in cases), flush=True)
    picks = list(zip(*[judge(cases, s, "judge labelled") for s in range(1, a.votes+1)]))
    grid = {al: sum(o[decide(o, p, al)]["ok"] for (_, o), p in zip(cases, picks)) for al in (0., .25, .5, 1., 2., 10.)}
    best = max(grid.values())
    alpha = min(al for al, n in grid.items() if n == best)
    if best-grid[0.] < 2: alpha = 0.  # Too small to separate from chance.
    print("Correct labelled disagreements by judge weight:", grid, "| chosen:", alpha, flush=True)
    votes = json.loads((CACHE/"v7_votes.json").read_text())
    pool = test[:a.limit] if a.limit else test
    final = {r["task_id"]: (rivals(r["task_id"], runs, weights) or [dict(outputs=[None]*len(r["inputs"]))])[0]["outputs"] for r in test}
    changed = judged = 0
    if alpha or a.limit:
        cases = [(r, o) for r in pool if votes[r["task_id"]]["share"] < a.open and len(o := rivals(r["task_id"], runs, weights)) > 1]
        judged = len(cases)
        picks = list(zip(*[judge(cases, s, "judge test") for s in range(1, a.votes+1)]))
        for (r, o), p in zip(cases, picks):
            i = decide(o, p, alpha)
            changed += i != 0
            final[r["task_id"]] = o[i]["outputs"]
    publish(final, CACHE/"v8.csv")
    print(f"Judged {judged} test tasks, changed {changed}. {(time.time()-began)/3600:.2f} hours", flush=True)
    (CACHE/"v8_done.json").write_text(json.dumps(dict(grid=grid, alpha=alpha, judged=judged, changed=changed, votes=a.votes, open=a.open)))
    if a.submit and changed:
        comp = "nthu-nlp-2026-assignment-4-code-generation"
        for cmd in (["submit", comp, "-f", str(CACHE/"v8.csv"), "-m", "V8 adaptive voting with a disagreement judge", "--wait", "120", "--poll-interval", "5"],
                    ["submissions", comp]):
            subprocess.run(["kaggle", "competitions", *cmd])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--votes", type=int, default=3)
    p.add_argument("--open", type=float, default=.75)
    p.add_argument("--calibration", type=int, default=103)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--submit", action="store_true")
    main(p.parse_args())
