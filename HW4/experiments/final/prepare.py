"""Regenerate the upstream sampling stages if needed. By Claude and OpenAI Codex."""
from lib import *
from v10 import drop_tests, QWEN, CODER, SHOTS
THIRD = ["Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"]
models = dict(qwen=QWEN, qwen3=THIRD, qwen0=QWEN, coder=CODER)
# Fixed from pass rates of 134 labelled tasks in the original first-pass run.
prior = dict(qwen=1.262241712449912, qwen3=1.262241712449912,
             qwen0=1.059772455351846, coder=0.8614824953791599)

def sample(stage, name, rows, seeds):
    jobs = [dict(messages=chat(r, SHOTS[name]), seed=1000*s+7) for s in seeds for r in rows]
    run = stage+"_"+name
    path = CACHE/(run+"_jobs.json")
    if path.exists():
        assert json.loads(path.read_text())["jobs"] == jobs, f"Input mismatch in {run}"
    think = name != "coder"
    options = dict(think=think, shots=SHOTS[name], temp=.6, batch=48 if think else 128,
                   max_tokens=8192 if think else 900, vision=name in ("qwen", "qwen0"), switch=think)
    result = run_worker(run, jobs, model=models[name], **options)["texts"]
    assert len(result) == len(jobs)
    return result

def prepare():
    bases = [(split, n) for split in ("label","test") for n in models]
    stages = bases+[("extra2","qwen"),("extra2","qwen3"),("extra3","coder")]
    if all((CACHE/f"{s}_{n}{suffix}.json").exists() for s,n in stages for suffix in ("","_jobs")):
        print("All first-pass samples available")
        return
    votes = {}
    def collect(stage, name, rows, seeds):
        texts = sample(stage, name, rows, seeds)
        if stage == "label": return
        for r, src in zip(rows*len(seeds), programs(rows*len(seeds), texts), strict=True):
            output = collect_outputs(r, drop_tests(src))
            votes.setdefault(r["task_id"],{}).setdefault(name,[]).append(signature(output))
    def confidence(r):
        total, scores = 0., Counter()
        for name, results in votes[r["task_id"]].items():
            w = prior[name]/math.sqrt(len(results))
            for key in results:
                if key: scores[key] += w
                total += w
        return max(scores.values(),default=0.)/total
    for split, name in bases:
        collect(split, name, dev+train if split=="label" else test, [1,2,3] if name=="coder" else [1])
    hard = [r for r in test if confidence(r)<.999]
    for n in ("qwen","qwen3"): collect("extra2",n,hard,[2])
    sample("extra3","coder",[r for r in test if confidence(r)<.8],[3])
