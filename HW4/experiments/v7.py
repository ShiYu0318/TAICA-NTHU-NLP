# AI disclosure: written with assistance from Claude and OpenAI Codex.
# Final system: at most three inference-only checkpoints (9B, 7B and one 8B chosen on labelled data).
# The third model is selected on train/dev only. Test tasks all share one prompt template.
exec(open("experiments/v6.py").read().split("\ndef main(a):\n")[0])
THIRD = {
    "rnj":     dict(model=("mlx-community/rnj-1-instruct-6bit", "439beafb0534b17257c8b0b7406632bcf10ce64f"), temp=.2),
    "seed":    dict(model=("mlx-community/Seed-Coder-8B-Instruct-6bit", "ace08505476334dfd7bcace07ac61d074ad70431"), temp=.6),
    "granite": dict(model=("mlx-community/granite-4.1-8b-6bit", "dcabcd0e9fdc5cb44a069f39dd688c08743922a4"), temp=.6),
}
for name, spec in THIRD.items():
    CONFIGS[name] = dict(think=False, shots=3, max_tokens=700, batch=16, chunk=64, **spec)

SHOW_CALLS = True
chat_with_calls = chat
def chat(row, shots):
    m = chat_with_calls(row, shots)
    if not SHOW_CALLS:
        m[1]["content"] = m[1]["content"].split("\n\nIt will be called like this:\n")[0]
    return m

use_plain = use
def use(spec):
    model, tok = use_plain(spec)
    for t in ("<|eot_id|>", "<|im_end|>"):  # Some conversions list only the base end token.
        if t in tok.get_vocab(): tok.add_eos_token(t)
    return model, tok

def label_run(name, seed, rows):
    out = {}
    for r, s in zip(rows, sample(name, rows, seed, f"labelled {name}#{seed}"), strict=True):
        out[r["task_id"]] = dict(source=s, outputs=collect_outputs(dict(r, inputs=calls(r)), s), ok=passes(r, s))
    return out

def log_odds(oks):
    p = (sum(oks)+1)/(len(oks)+2)
    return max(.05, math.log(p/(1-p)))

def vote_accuracy(rows, runs, weights):
    picks = [tally(r["task_id"], runs, weights)["item"] for r in rows]
    return sum(bool(p and p["ok"]) for p in picks)

def choose_third(rows):
    """Compare candidates alone and inside the vote, on labelled tasks only."""
    runs, weights, table = {}, {}, {}
    def add(name):
        runs[name] = [label_run(name, s, rows) for s in (1, 2)]
        oks = [x["ok"] for run in runs[name] for x in run.values()]
        weights[name] = log_odds(oks)
        table[name] = dict(alone=[sum(x["ok"] for x in run.values()) for run in runs[name]], weight=weights[name])
        print(name, table[name], "of", len(rows), flush=True)
    for name in ("coder_shots", "direct_shots"): add(name)
    base = {n: runs[n] for n in ("coder_shots", "direct_shots")}
    baseline = vote_accuracy(rows, base, weights)
    print("Two-model vote:", baseline, "of", len(rows), flush=True)
    for name in THIRD:
        try:
            add(name)
            table[name]["vote"] = vote_accuracy(rows, dict(base, **{name: runs[name]}), weights)
            print("Vote with", name, table[name]["vote"], "of", len(rows), flush=True)
        except Exception as e:
            print(name, "skipped:", repr(e)[:300], flush=True)
    ready = [n for n in THIRD if "vote" in table.get(n, {})]
    best = max(ready, key=lambda n: (table[n]["vote"], sum(table[n]["alone"])), default=None)
    if best and table[best]["vote"] < baseline: best = None
    print("Third model:", best, flush=True)
    return best, weights, dict(tasks=len(rows), baseline=baseline, table=table, chosen=best)

def main(a):
    global SHOW_CALLS
    began = time.time()
    SHOW_CALLS = not a.no_calls
    stem = "v7_nocalls" if a.no_calls else "v7"
    labelled = dev+train[:a.calibration]
    third, weights, report = choose_third(labelled)
    if not a.no_calls:  # Measure how much the argument tuples matter.
        SHOW_CALLS = False
        report["without_calls"] = {n: sum(x["ok"] for x in label_run(n, 1, labelled).values()) for n in ("coder_shots", "direct_shots")}
        SHOW_CALLS = True
        print("Without call examples:", report["without_calls"], flush=True)
    (CACHE/(stem+"_selection.json")).write_text(json.dumps(report))
    pool = test[:a.limit] if a.limit else test
    if a.no_calls:
        runs = {}
        weights["think_shots"] = calibrate("think_shots", dev+train[:40])["weight"]
    else:
        saved = json.loads((CACHE/"v5_runs.json").read_text())
        runs = saved["runs"]
        weights["think_shots"] = saved["calibration"]["think_shots"]["weight"]
    def votes_now():
        return {r["task_id"]: tally(r["task_id"], runs, weights) for r in pool}
    def save():
        votes = votes_now()
        (CACHE/(stem+"_runs.json")).write_text(json.dumps(dict(weights=weights, runs=runs)))
        (CACHE/(stem+"_votes.json")).write_text(json.dumps({k: {n: v[n] for n in ("share", "clusters", "drawn")} for k, v in votes.items()}))
        if not a.limit:
            publish({k: v["item"]["outputs"] if v["item"] else [None]*len(lookup[k]["inputs"]) for k, v in votes.items()}, CACHE/(stem+".csv"))
        print("share below 0.6:", sum(v["share"] < .6 for v in votes.values()), "no candidate:", sum(v["item"] is None for v in votes.values()), flush=True)
        return votes
    def extend(name, seed, rows):
        sources = sample(name, rows, seed, f"{name}#{seed}")
        run = {r["task_id"]: dict(source=s, outputs=collect_outputs(r, s)) for r, s in zip(rows, sources, strict=True)}
        print(f"{name}#{seed} ran {sum(bool(x['outputs']) for x in run.values())}/{len(rows)}", flush=True)
        runs.setdefault(name, []).append(run)
    if a.no_calls:
        for seed in range(1, 4): extend("coder_shots", seed, pool)
        extend("direct_shots", 1, pool)
    if third: extend(third, 1, pool)
    if a.no_calls: extend("think_shots", 1, pool)
    votes = save()
    focus = [r for r in pool if votes[r["task_id"]]["share"] < .999]
    print("Tasks with any disagreement:", len(focus), flush=True)
    if third:
        for seed in range(2, 5): extend(third, seed, focus)
    for seed in range(2 if a.no_calls else 1, 5): extend("direct_shots", seed, focus)
    votes = save()
    longest = 0.
    for i in range(a.rounds):
        rows = [r for r in focus if votes[r["task_id"]]["share"] < a.settled]
        if not rows or (time.time()-began+longest*len(rows))/3600 > a.hours:
            print("Stop before round", i+1, "with", len(rows), "open tasks"); break
        t0 = time.time()
        extend(("think_plain_4k", "think_shots_4k")[i % 2], 11+i, rows)
        longest = max(longest, (time.time()-t0)/len(rows))
        votes = save()
    print("Finished after", round((time.time()-began)/3600, 2), "hours", flush=True)
    (CACHE/(stem+"_done.json")).write_text(json.dumps(dict(selection=report, samples={n: [len(s) for s in r] for n, r in runs.items()})))
    if a.submit and not a.limit:
        comp = "nthu-nlp-2026-assignment-4-code-generation"
        for cmd in (["submit", comp, "-f", str(CACHE/(stem+".csv")), "-m", "V7 three-model adaptive execution voting"+(" without call examples" if a.no_calls else ""), "--wait", "120", "--poll-interval", "5"],
                    ["submission-limits", comp]):
            subprocess.run(["kaggle", "competitions", *cmd])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=9)
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--settled", type=float, default=.75)
    p.add_argument("--calibration", type=int, default=103)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-calls", action="store_true")
    p.add_argument("--submit", action="store_true")
    main(p.parse_args())
