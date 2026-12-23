# AI disclosure: written with assistance from Claude and OpenAI Codex.
# Adaptive execution voting on top of the V5 samples. Tasks are revisited only when their own samples disagree.
# Selection by executed-output agreement follows MBR-Exec (arXiv:2204.11454) and DOCE (arXiv:2408.13745).
# No per-task cues, reference answers or leaderboard feedback are used.
exec(open("experiments/v5.py").read().split("\ndef main(a):\n")[0])
CONFIGS["direct_shots"] = dict(model=THINKER, think=False, shots=3, temp=.6, max_tokens=700, batch=16, chunk=64)
for base in ("think_plain", "think_shots"):
    CONFIGS[base+"_4k"] = dict(CONFIGS[base], max_tokens=4096)
# Both reasoning prompts use the same checkpoint and share the calibrated weight.
FAMILY = {"think_shots_4k": "think_shots", "think_plain_4k": "think_shots"}

def signature(v):
    """Vote key with a small float tolerance, so rounding noise does not split a cluster."""
    if isinstance(v, float):
        return int(v) if v.is_integer() and abs(v) < 1e15 else float(f"{v:.8g}")
    if isinstance(v, list): return tuple(map(signature, v))
    if isinstance(v, dict): return ("dict", tuple((k, signature(v[k])) for k in sorted(v)))
    return ("bool", v) if isinstance(v, bool) else v

def tally(k, runs, weights):
    """Repeated samples of one prompt are correlated, so n samples count as sqrt(n) independent ones."""
    score, item, drawn = Counter(), {}, 0
    for name, samples in runs.items():
        seen = [s[k] for s in samples if k in s]
        drawn += len(seen)
        for s in seen:
            if s["outputs"]:
                v = signature(s["outputs"])
                score[v] += weights[FAMILY.get(name, name)]/math.sqrt(len(seen))
                item.setdefault(v, s)
    ranked = score.most_common(2)
    total = sum(w/math.sqrt(n)*n for name, w, n in ((name, weights[FAMILY.get(name, name)], sum(k in s for s in samples))
                                                    for name, samples in runs.items()) if n)
    return dict(item=item[ranked[0][0]] if ranked else None, share=ranked[0][1]/total if ranked else 0.,
                clusters=len(score), drawn=drawn)

def main(a):
    began = time.time()
    saved = json.loads((CACHE/"v5_runs.json").read_text())
    runs = saved["runs"]
    weights = {n: c["weight"] for n, c in saved["calibration"].items()}
    pool = test[:a.limit] if a.limit else test
    def save():
        votes = {r["task_id"]: tally(r["task_id"], runs, weights) for r in test}
        out = {k: v["item"]["outputs"] if v["item"] else [None]*len(lookup[k]["inputs"]) for k, v in votes.items()}
        publish(out, CACHE/"v6.csv")
        (CACHE/"v6_runs.json").write_text(json.dumps(dict(weights=weights, runs=runs)))
        (CACHE/"v6_votes.json").write_text(json.dumps({k: {n: v[n] for n in ("share", "clusters", "drawn")} for k, v in votes.items()}))
        print("share below 0.6:", sum(v["share"] < .6 for v in votes.values()), "no candidate:", sum(v["item"] is None for v in votes.values()), flush=True)
        return votes
    def extend(name, seed, rows):
        sources = sample(name, rows, seed, f"{name}#{seed}")
        run = {r["task_id"]: dict(source=s, outputs=collect_outputs(r, s)) for r, s in zip(rows, sources, strict=True)}
        print(f"{name}#{seed} ran {sum(bool(x['outputs']) for x in run.values())}/{len(rows)}", flush=True)
        runs.setdefault(name, []).append(run)
    votes = {r["task_id"]: tally(r["task_id"], runs, weights) for r in pool}
    focus = [r for r in pool if votes[r["task_id"]]["share"] < .999]
    print("Tasks with any disagreement:", len(focus), flush=True)
    weights["direct_shots"] = calibrate("direct_shots", dev+train[:a.calibration])["weight"]
    for seed in range(1, 5):
        extend("direct_shots", seed, focus)
    votes = save()
    longest = 0.
    for i in range(a.rounds):
        rows = [r for r in focus if votes[r["task_id"]]["share"] < a.settled]
        estimate = longest*len(rows)
        if not rows or (time.time()-began+estimate)/3600 > a.hours:
            print("Stop before round", i+1, "with", len(rows), "open tasks"); break
        t0 = time.time()
        extend(("think_plain_4k", "think_shots_4k")[i % 2], 11+i, rows)
        longest = max(longest, (time.time()-t0)/len(rows))
        votes = save()
    print("V6 finished after", round((time.time()-began)/3600, 2), "hours", flush=True)
    (CACHE/"v6_done.json").write_text(json.dumps({n: [len(s) for s in r] for n, r in runs.items()}))
    if a.submit:
        comp = "nthu-nlp-2026-assignment-4-code-generation"
        for cmd in (["submit", comp, "-f", str(CACHE/"v6.csv"), "-m", "V6 adaptive execution voting", "--wait", "120", "--poll-interval", "5"],
                    ["submission-limits", comp]):
            subprocess.run(["kaggle", "competitions", *cmd])

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hours", type=float, default=7)
    p.add_argument("--rounds", type=int, default=8)
    p.add_argument("--settled", type=float, default=.75)
    p.add_argument("--calibration", type=int, default=40)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--submit", action="store_true")
    main(p.parse_args())
