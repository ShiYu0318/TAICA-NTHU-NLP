"""Zero-shot generation on official dev only. Codex, no link to final inference."""
from pathlib import Path
import statistics
folder=Path(__file__).resolve().parents[1]
exec((folder/"solver.py").read_text().split("MODEL_KEY = REV")[0])
exec((folder/"comparison.py").read_text().split('zero = evaluate')[0])
for t in (.25,.65):
    scores=[evaluate(f'dev_T{int(t*100)}_{seed}',temp=t,seed=seed) for seed in (2026,2027,2028)]
    print("Temperature",t,"counts",list(map(sum,scores)),"any",sum(map(any,zip(*scores))),flush=True)
