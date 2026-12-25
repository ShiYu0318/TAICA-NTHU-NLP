import pickle
import pipeline as V
from pipeline import *
V.FAMILY["qwen3"]="third"
runs=pickle.load(open("runs.pkl","rb"))
Q=["qwen","qwen0"]; C=["coder","coder/chat3","coder/mbpp","coder/file"]; B=["qwenbase/mbpp","qwenbase/file"]
sets={"V9/V10 set":Q+["qwen3","coder"],"qwen3+all coder":Q+["qwen3"]+C,"qwen3+chat3,file":Q+["qwen3","coder","coder/chat3","coder/file"],"qwen3+mbpp,file":Q+["qwen3","coder","coder/mbpp","coder/file"],"V11 set":Q+C+B,"Q+qwen3":Q+["qwen3"],"4 models (not allowed)":Q+["qwen3"]+C+B}
for n,k in sets.items():
    part={x:runs[x] for x in k}; w={x:log_odds(x,part) for x in k}
    T=[(r,tally(r["task_id"],part,w)) for r in V.labelled]
    vote=sum(bool(t) and t[0]["ok"] for _,t in T); any_=sum(any(o["ok"] for o in t) for _,t in T)
    op=[c for c in T if len(c[1])>1 and c[1][0]["share"]<.85]
    calm=[t for _,t in T if t and t[0]["share"]>=.85]
    te=[tally(r["task_id"],part,w) for r in test]
    fam=[f for f in ("share_qwen","share_coder","share_third") if f in op[0][1][0]]
    h,q=held_out(op,fam); h1,q1=held_out(op,["share"])
    print(f"{n:24s} vote {vote} any {any_} of 131 | open {len(op)} solvable {sum(any(o['ok'] for o in t) for _,t in op)} opts {np.mean([len(t) for _,t in op]):.1f} | share {h1} {q1:.3f} fam {h} {q:.3f} | calm right {sum(t[0]['ok'] for t in calm)}/{len(calm)} | test open {sum(len(t)>1 and t[0]['share']<.85 for t in te)}")
