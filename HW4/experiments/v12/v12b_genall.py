# vLLM worker: sampling, reasoning and scoring. AI disclosure: written with assistance from Anthropic Claude.
import json, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams

def main():
    s = json.loads(Path(sys.argv[1]).read_text())
    extra = dict(limit_mm_per_prompt={"image": 0, "video": 0}) if s.get("vision") else {}
    if s["mode"] == "score": extra["max_num_batched_tokens"] = 1024
    if s["mode"] != "think": extra["enforce_eager"] = True
    llm = LLM(model=s["model"][0], revision=s["model"][1], dtype="float16", tensor_parallel_size=2, max_model_len=s["length"],
              gpu_memory_utilization=dict(score=.7, sample=.88, think=.9)[s["mode"]], max_num_seqs=dict(score=16, sample=128, think=48)[s["mode"]],
              trust_remote_code=False, **extra)
    tok, out, t0 = llm.get_tokenizer(), Path(s["out"]), time.time()
    def encode(text): return tok.encode(text, add_special_tokens=False)
    def prompt(j):
        if "raw" in j: return encode(j["raw"])[-3300:]
        return encode(tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True, **s.get("template", {})))
    def save(data):
        print(f"TOKENS stage finished, SECONDS {time.time()-t0:.0f}", flush=True)
        out.with_suffix(".tmp").write_text(json.dumps(data))
        out.with_suffix(".tmp").replace(out)
    if s["mode"] == "score":
        pre = [encode(j["prefix"])[-3200:] for j in s["jobs"]]
        tgt = [encode(j["target"])[:600] for j in s["jobs"]]
        res = llm.generate([dict(prompt_token_ids=p+t) for p, t in zip(pre, tgt)], SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
        return save(dict(total=[sum(r.prompt_logprobs[len(p)+i][t].logprob for i, t in enumerate(ts)) for r, p, ts in zip(res, pre, tgt)]))
    prompts = [prompt(j) for j in s["jobs"]]
    def params(j, n):
        return SamplingParams(n=j.get("n", 1), temperature=s["temp"], top_p=.95, seed=j["seed"], max_tokens=n, stop=j.get("stop"), top_k=20 if s["mode"] == "think" else -1)
    part = out.with_suffix(".part")
    if s["mode"] == "think" and part.exists(): first = json.loads(part.read_text())
    else:
        res = llm.generate([dict(prompt_token_ids=p) for p in prompts], [params(j, s["max_tokens"]) for j in s["jobs"]])
        if s["mode"] == "sample": return save(dict(texts=[[o.text for o in r.outputs] for r in res]))
        first = [dict(text=r.outputs[0].text, ids=list(r.outputs[0].token_ids), full=r.outputs[0].finish_reason == "length") for r in res]
        part.write_text(json.dumps(first))  # The long part is safe even if the next step is interrupted.
    texts = [f["text"] for f in first]
    cut = [i for i, f in enumerate(first) if f["full"] and "</think>" not in f["text"]]
    print(f"TOKENS {sum(len(f['ids']) for f in first)} CUT {len(cut)}/{len(first)} SECONDS {time.time()-t0:.0f}", flush=True)
    if cut:  # Close unfinished reasoning and ask for the answer directly.
        close = encode("\n</think>\n\n"+s["close"])
        more = llm.generate([dict(prompt_token_ids=prompts[i]+first[i]["ids"]+close) for i in cut], [params(s["jobs"][i], s["tail"]) for i in cut])
        for i, r in zip(cut, more): texts[i] += "</think>\n\n"+s["close"]+r.outputs[0].text
    save(dict(texts=texts))

if __name__ == "__main__":
    main()
