# vLLM worker with several samples per prompt, raw or chat. AI disclosure: written with assistance from Anthropic Claude.
import json, sys, time
from pathlib import Path
from vllm import LLM, SamplingParams

def main():
    s = json.loads(Path(sys.argv[1]).read_text())
    extra = dict(limit_mm_per_prompt={"image": 0, "video": 0}) if s.get("vision") else {}
    llm = LLM(model=s["model"], dtype="float16", tensor_parallel_size=2, max_model_len=4096, gpu_memory_utilization=.88,
              max_num_seqs=128, trust_remote_code=False, enforce_eager=True, **extra)
    tok, t0 = llm.get_tokenizer(), time.time()
    prompts, params = [], []
    for j in s["jobs"]:
        text = j.get("raw")
        if text is None: text = tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True, **s.get("template", {}))
        prompts.append(dict(prompt_token_ids=tok.encode(text, add_special_tokens=False)[-3300:]))
        params.append(SamplingParams(n=j["n"], temperature=j["temp"], top_p=.95, seed=j["seed"], max_tokens=700, stop=j.get("stop")))
    res = llm.generate(prompts, params)
    print(f"TOKENS {sum(len(o.token_ids) for r in res for o in r.outputs)} SECONDS {time.time()-t0:.0f}", flush=True)
    out = Path(s["out"])
    out.with_suffix(".tmp").write_text(json.dumps(dict(texts=[[o.text for o in r.outputs] for r in res])))
    out.with_suffix(".tmp").replace(out)

if __name__ == "__main__":
    main()
