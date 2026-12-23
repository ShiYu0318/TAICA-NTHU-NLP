# AI disclosure: written with assistance from Anthropic Claude.
import json, os, sys, time
os.environ["NCCL_P2P_DISABLE"] = "1"
from pathlib import Path
from vllm import LLM, SamplingParams

def main():
    s = json.loads(Path(sys.argv[1]).read_text())
    extra = dict(limit_mm_per_prompt={"image": 0, "video": 0}) if s.get("vision") else {}
    llm = LLM(model=s["model"][0], revision=s["model"][1], dtype="float16", tensor_parallel_size=s.get("gpus", 2),
              max_model_len=s["max_tokens"]+4096, gpu_memory_utilization=s.get("memory", .9),
              max_num_seqs=s.get("batch", 64), enforce_eager=True, **extra)
    tok = llm.get_tokenizer()
    think = s["think"]
    kwargs = dict(enable_thinking=think) if s.get("switch", True) else {}
    prompts = [tok.encode(tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True, **kwargs),
                          add_special_tokens=False) for j in s["jobs"]]
    def params(j, n):
        return SamplingParams(temperature=s["temp"], top_p=s.get("top_p", .95), top_k=20, seed=j["seed"],
                              presence_penalty=s.get("presence", 0.), max_tokens=n, skip_special_tokens=True)
    t0 = time.time()
    res = llm.generate([dict(prompt_token_ids=p) for p in prompts], [params(j, s["max_tokens"]) for j in s["jobs"]])
    texts = [r.outputs[0].text for r in res]
    tokens = [len(r.outputs[0].token_ids) for r in res]
    cut = [i for i, r in enumerate(res) if think and r.outputs[0].finish_reason == "length" and "</think>" not in texts[i]]
    print(f"TOKENS {sum(tokens)} SECONDS {time.time()-t0:.0f} RATE {sum(tokens)/(time.time()-t0):.0f} tok/s CUT {len(cut)}/{len(res)}", flush=True)
    if cut:
        close = tok.encode(s.get("close", "\n</think>\n\n```python\n"), add_special_tokens=False)
        more = llm.generate([dict(prompt_token_ids=prompts[i]+list(res[i].outputs[0].token_ids)+close) for i in cut],
                            [params(s["jobs"][i], 900) for i in cut])
        for i, r in zip(cut, more):
            texts[i] += ("</think>\n```python\n" if s.get("fence", True) else "</think>\n\nAnswer:")+r.outputs[0].text
    out = Path(s["out"])
    out.with_suffix(".tmp").write_text(json.dumps(dict(texts=texts, tokens=tokens, cut=cut)))
    out.with_suffix(".tmp").replace(out)

if __name__ == "__main__":
    main()
