# vLLM worker for V10. AI disclosure: written with assistance from Anthropic Claude.
import json, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams

def main():
    s = json.loads(Path(sys.argv[1]).read_text())
    extra = dict(limit_mm_per_prompt={"image": 0, "video": 0}) if s.get("vision") else {}
    if s.get("score"): extra["max_num_batched_tokens"] = 1024
    llm = LLM(model=s["model"][0], revision=s["model"][1], dtype="float16", tensor_parallel_size=2,
              max_model_len=s["max_tokens"]+4096, gpu_memory_utilization=s.get("memory", .9),
              max_num_seqs=s.get("batch", 64), trust_remote_code=False, **extra)
    tok = llm.get_tokenizer()
    out, t0 = Path(s["out"]), time.time()
    def save(data):
        out.with_suffix(".tmp").write_text(json.dumps(data))
        out.with_suffix(".tmp").replace(out)
    if s.get("score"):
        pre = [tok.encode(j["prefix"], add_special_tokens=False)[-3200:] for j in s["jobs"]]
        tgt = [tok.encode(j["target"], add_special_tokens=False)[:600] for j in s["jobs"]]
        res = llm.generate([dict(prompt_token_ids=p+t) for p, t in zip(pre, tgt)],
                           SamplingParams(temperature=0, max_tokens=1, prompt_logprobs=0))
        total = [sum(r.prompt_logprobs[len(p)+i][t].logprob for i, t in enumerate(ts)) for r, p, ts in zip(res, pre, tgt)]
        print(f"TOKENS scored {len(res)} SECONDS {time.time()-t0:.0f}", flush=True)
        return save(dict(total=total))
    think = s["think"]
    kwargs = dict(enable_thinking=think) if s.get("switch", True) else {}
    prompts = [tok.encode(tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True, **kwargs),
                          add_special_tokens=False) for j in s["jobs"]]
    def params(j, n):
        return SamplingParams(temperature=s["temp"], top_p=.95, top_k=20, seed=j["seed"], max_tokens=n, skip_special_tokens=True)
    res = llm.generate([dict(prompt_token_ids=p) for p in prompts], [params(j, s["max_tokens"]) for j in s["jobs"]])
    texts = [r.outputs[0].text for r in res]
    tokens = [len(r.outputs[0].token_ids) for r in res]
    cut = [i for i, r in enumerate(res) if think and r.outputs[0].finish_reason == "length" and "</think>" not in texts[i]]
    print(f"TOKENS {sum(tokens)} SECONDS {time.time()-t0:.0f} CUT {len(cut)}/{len(res)}", flush=True)
    if cut:  # Close unfinished reasoning and ask for the answer directly.
        close = tok.encode("\n</think>\n\n"+s["close"], add_special_tokens=False)
        more = llm.generate([dict(prompt_token_ids=prompts[i]+list(res[i].outputs[0].token_ids)+close) for i in cut],
                            [params(s["jobs"][i], 900) for i in cut])
        for i, r in zip(cut, more): texts[i] += "</think>\n\n"+s["close"]+r.outputs[0].text
    save(dict(texts=texts, tokens=tokens, cut=cut))

if __name__ == "__main__":
    main()
