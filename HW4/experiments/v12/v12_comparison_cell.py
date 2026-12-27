RUN_COMPARISON = False
if RUN_COMPARISON:
    from lib import *
    import mlx.core as mx
    mx.set_cache_limit(512*1024**2)
    from mlx_lm import load, batch_generate
    from mlx_lm.sample_utils import make_sampler
    from huggingface_hub import snapshot_download
    MODEL = "mlx-community/Qwen3.5-9B-4bit"
    REV = "8b2b98c00a6b4d291155e4890773ca8f769aee53"

    def terms(row):
        return set(re.findall("[a-z0-9]+",row["prompt"].lower()))
    df = Counter(t for r in train for t in terms(r))
    def nearest(row):
        query = terms(row)
        def score(r):
            words = terms(r)
            return sum(math.log(104/(1+df[w]))**2 for w in sorted(words & query))/math.sqrt(len(words))
        return max(train,key=score)

    def messages(row,icl=False,hint=""):
        rules = ("Write a concise general Python solution. Return only Python source including standard library imports. "
                 "Use the exact signature. Obey the specified return type, ordering, boundaries and tie rules. "
                 "Do not include tests, explanations, print statements or hardcoded answers. "+hint)
        chat = [dict(role="system",content=rules)]
        if icl:
            example = nearest(row)
            chat.extend([dict(role="user",content=example["prompt"]),dict(role="assistant",content=example["code"])])
        request = row["prompt"]
        if "inputs" in row:
            request += "\nExamples of argument tuples for type and shape context:\n"+"\n".join(row["inputs"])[:1200]
        return chat+[dict(role="user",content=request)]

    def generate(rows, temp=0., icl=False, hint="", seed=2026, batch=16):
        answers = []
        for start in range(0,len(rows),batch):
            group = rows[start:start+batch]
            chats = [messages(r,icl,hint) for r in group]
            key = hashlib.sha256(json.dumps([MODEL_KEY,chats,temp,seed,start]).encode()).hexdigest()
            path = CACHE/(key+".json")
            if not path.exists():
                mx.random.seed(seed+start)
                tokens = [tokenizer.encode(tokenizer.apply_chat_template(chat,tokenize=False,
                          add_generation_prompt=True,enable_thinking=False),add_special_tokens=False) for chat in chats]
                raw = batch_generate(model,tokenizer,tokens,max_tokens=512,
                        sampler=make_sampler(temp=temp,top_p=.95),completion_batch_size=batch,
                        prefill_batch_size=min(4,batch)).texts
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(raw))
                tmp.replace(path)
            answers.extend(clean_code(s,r) for s,r in zip(json.loads(path.read_text()),group,strict=True))
            print(len(answers),"/",len(rows),flush=True)
        return answers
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