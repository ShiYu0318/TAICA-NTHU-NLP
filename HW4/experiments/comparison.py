# Small model ablation: hold the model and dev tasks fixed.
import subprocess, sys, gc
SMALL = "Qwen/Qwen3.5-0.8B"
small_dir = snapshot_download(SMALL, revision="2fc06364715b967f1860aea9cf38778875588b17",allow_patterns=["*.json","*.safetensors","*.jinja","*.txt"])
model,tokenizer = load(small_dir)
def evaluate(name, **kwargs):
    sources = generate(dev,**kwargs)
    passed = [passes(r,s) for r,s in zip(dev,sources,strict=True)]
    (CACHE/(name+".json")).write_text(json.dumps(dict(passed=passed,sources=sources)))
    print(name,sum(passed),len(dev),flush=True)
    return passed

MODEL_KEY = SMALL
zero = evaluate("small_zero")
one = evaluate("small_one",icl=True)
warm = evaluate("small_warm",temp=.65)
lora_data = CACHE/"sft"
lora_data.mkdir(exist_ok=True)
for split, rows in [("train",train),("valid",dev)]:
    with (lora_data/(split+".jsonl")).open("w") as f:
        for r in rows:
            f.write(json.dumps({"messages":messages(r)+[dict(role="assistant",content=r["code"].strip())]})+"\n")
del model,tokenizer
gc.collect()
mx.clear_cache()
adapters = CACHE/"adapters"
subprocess.run([sys.executable,"-m","mlx_lm","lora","--model",small_dir,
    "--data",str(lora_data),"--train","--mask-prompt","--num-layers","8",
    "--batch-size","2","--iters","51","--learning-rate","0.0001",
    "--adapter-path",str(adapters),"--seed","2026","--val-batches","2"],check=True)
model,tokenizer = load(small_dir,adapter_path=str(adapters))
MODEL_KEY = SMALL+"-lora51"
tuned = evaluate("small_lora")
del model,tokenizer
gc.collect()
mx.clear_cache()
