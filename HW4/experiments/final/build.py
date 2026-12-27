"""Build the delivered notebook from the verified stages. Codex and Claude."""
from pathlib import Path
import json, zipfile, hashlib, re, sys

base=Path(__file__).resolve().parent
hw=base.parents[1]
work=hw/"runs/resume"
src=work/"orig10"
dest=work/"package10"
dest.mkdir(exist_ok=True)
name="NLP_HW4_NCU_114502540"
chosen="v10_share_judge_coder.csv"
assert (work/"replay10"/chosen).read_bytes()==(src/chosen).read_bytes()
template=''.join(json.loads((hw/'Assignment4/sample_code.ipynb').read_text())['cells'][-1]['source'])
models="Qwen/Qwen3.5-9B, Qwen/Qwen3-8B, Qwen/Qwen2.5-Coder-7B-Instruct"
answers=[
"""I used three frozen models in FP16 on two Kaggle T4 GPUs. I retrieved three examples from train by squared inverse document frequency overlap, excluding self matches. The prompt includes the calls supplied for the current task to show argument types. Qwen3.5-9B generates code with and without examples, Qwen3-8B with examples, and the coder draws three samples with examples. The initial temperature is 0.6. For uncertain tasks the system draws additional samples. In the second stage it adds eight coder samples at 0.8 and five 9B reasoning samples at 0.6 if the first vote does not have exactly one output group.

I parse the Python, remove top-level tests and run each function on all supplied calls in the course WASI sandbox. A vote is for a complete vector of outputs. A configuration's weight is the smoothed log odds of its success on train and dev, multiplied by min(2, sqrt(sample count)) to discount correlated samples. I keep up to five distinct groups. The approach is related to [execution-based voting](https://arxiv.org/abs/2204.11454).

The 9B judge reads the task and the calls where outputs differ, with two train examples. It votes three times with shuffled options. Independently the coder scores the outputs as completions of Python assertions after three solved train tasks. I clip the log-likelihood deficit to six nats and scale it to [−1, 0]. A nonnegative conditional logistic regression combines vote share, judge frequency and this likelihood feature. I fit these scalar weights only on labelled examples with a correct option. No language model weights change.""",
"""I compared Qwen3.5-0.8B on all 31 dev tasks in a separate Apple MLX experiment, using the same official tests and greedy decoding. Zero-shot solved 12, one retrieved training example solved 10, and supervised LoRA solved 3. One-shot fixed three zero-shot failures but broke five successes. The adapter lost nine successes and gained none. It trained on 103 programs for 51 updates with batch size 2, rank 8 on the last eight layers, learning rate 0.0001 and prompt masking. Its sampled validation loss rose from 1.270 to 1.493. The result favors in-context learning over this fine-tuning setup, although zero-shot won the comparison. The small validation set and single training run limit generalization.""",
"""On the same 0.8B model a single zero-shot sample at temperature 0.65 solved 9/31 versus 12/31 for greedy decoding. It lost three tasks and gained none. I did not use beam search. The useful diversity for my method is distinct execution results, so many beams that differ only in variable names would give little extra information.

On 134 labelled tasks the initial execution vote solved 105. Adding eight coder samples on disputed tasks reduced that to 104. Five more reasoning samples reduced it to 102. The number of tasks with a correct option among the top five moved from 113 to 112. Extra sampling can push a rare correct solution out of the shortlist, which motivated a separate judge. These stages also change the mix of models and prompts, so they do not isolate temperature.""",
"""**What changed the score.** The initial three-model vote scored 0.9300 on the public leaderboard. With the expanded sample pool, vote plus coder likelihood scored 0.9250. Adding the judge to the same pool changed 21 of 600 selections relative to voting alone and scored 0.9400. The gain versus the likelihood-only system is 1.5 percentage points.

On the 49 labelled tasks with competing outputs, only 38 had a correct candidate. Leaving one task out when fitting the ranking coefficients, vote share alone got 28 right, vote plus coder likelihood 30 and the full system 29. This small comparison preferred the version without a judge by one task. I selected the three-signal version using its public result. The public score is therefore a selection metric. The candidate weights and prompt design also use labelled data, so this is only a check of the ranking stage. A judge can resolve disagreement but cannot recover any of the 11 missing correct outputs. In addition, 228 of 648 judge generations reached the 4096-token cap and had to finish with a forced answer cue.

**Reproduction.** I include the saved generation stages as requested in the [course discussion](https://cool.ntu.edu.tw/courses/62124/discussion_topics/560642). The notebook reruns extraction, sandbox execution, voting, likelihood aggregation and coefficient fitting. The public score refers to the selected three-signal CSV. Uncached generation takes multiple GPU sessions and resampling can affect the output. I excluded earlier submissions that used task-specific hints under the [updated rules](https://cool.ntu.edu.tw/courses/62124/discussion_topics/560671). Their prompts and answers are absent from this system.""",
"""OpenAI Codex and Anthropic Claude wrote and revised code, ran experiments, analyzed labelled results, helped select submissions and drafted this report. Codex wrote task-specific hints in earlier discarded experiments. The submitted pipeline uses no such hints or external inference services. I used the [course starter](https://github.com/IKMLab/NTHU_Natural_Language_Processing/tree/main/2026/Assignments/Assignment4) for the sandbox, parsing and report template, [vLLM](https://github.com/vllm-project/vllm) for generation, [MLX LM](https://github.com/ml-explore/mlx-lm) for the separate comparison, and weights from [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) and [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B). Only the first three are in the submission pipeline."""
]
def fill(public,answers):
    substitutions=[('Kaggle username: ','shiyu0318'),('public leaderboard score:'," "+public),('Language Model List: ',models)]
    parts=template.split('Answer:')
    assert len(parts)==6
    report=parts[0]+''.join("Answer: "+a+tail for a,tail in zip(answers,parts[1:]))
    for k,v in substitutions:
        assert report.count(k)==1
        report=report.replace(k,k+v,1)
    check=report
    for k,v in substitutions: check=check.replace(k+v,k,1)
    for a in answers: check=check.replace("Answer: "+a,"Answer:",1)
    assert check==template
    return report

def build():
    keep=[p for p in sorted((src/'runs').glob('*.json')) if re.fullmatch(r'(?:(?:label|test)_(?:qwen0?|qwen3|coder)|extra2_qwen3?|extra3_coder)(?:_jobs)?[.]json|v10_(?:coder|qwen|judge|likelihood_coder)[.]json',p.name)]
    assert len(keep)==26
    cells=[]
    def add(t,s):
        c=dict(cell_type=t,metadata={},id='stage-'+str(len(cells)),source=s.splitlines(True))
        if t=='code': c.update(execution_count=None,outputs=[])
        cells.append(c)
    add('markdown',"""# HW4 · Choosing programs by execution
Extract the ZIP first. Keep the accompanying `runs/` next to the notebook, or attach that folder as a private Kaggle input. Attach the [official competition files](https://www.kaggle.com/competitions/nthu-nlp-2026-assignment-4-code-generation/data) or extract them into `data/`. Run all cells to reproduce the submission on CPU. The cache contains model responses, prompts and likelihoods. No final predictions are read.

For fresh generation use a new working directory, set REPLAY to False and enable two T4 GPUs with internet. Save the runs folder between sessions and continue with the same setting. Each completed generation stage is reused. Start a fresh kernel before changing modes.""")
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in keep}
    add("code",'''# AI disclosure. Claude and OpenAI Codex implemented the pipeline and verification.
from pathlib import Path
import hashlib, sys, subprocess, shutil
REPLAY = True
expected = '''+repr(hashes)+'''
cache = Path("runs")
cache.mkdir(exist_ok=True)
if REPLAY:
    if not (cache/"v10_judge.json").exists():
        root = next(Path("/kaggle/input").rglob("v10_judge.json"), None)
        if root is None: raise FileNotFoundError("Extract runs/ beside the notebook or attach it as input")
        for f in expected: shutil.copyfile(root.parent/f,cache/f)
    for f,digest in expected.items():
        assert hashlib.sha256((cache/f).read_bytes()).hexdigest()==digest, f
packages=["wasi-python==0.1.8","wasmtime==51.0.0","scipy","numpy"]
if not REPLAY: packages.append("vllm==0.35.0")
from importlib.metadata import version, PackageNotFoundError
def needed(pkg):
    name,sep,v=pkg.partition("==")
    try: current=version(name)
    except PackageNotFoundError: return True
    return bool(sep and current!=v)
missing=list(filter(needed,packages))
if missing: subprocess.run([sys.executable,"-m","pip","install","-q","--no-user",*missing],check=True)''')
    pipe=(base.parent/'kaggle_v10.py').read_text()
    pipe=pipe[:pipe.index('    signals = ["share"]')]+'''    names = ["share", "judge", "coder"]
    add_likelihood(cases, "coder", CODER)
    add_judge(cases, (1,2,3))
    known = [c for c in cases if c[0]["task_id"] in gold]
    unknown = [c for c in cases if c[0]["task_id"] not in gold]
    w = fit(known, names)
    for r,t in unknown: final[r["task_id"]] = t[pick(t,names,w)]["outputs"]
    log("Selected signals", names, w)
    publish(final, "submission.csv")
'''
    for title,f,s in [('Data, retrieval and WASI','lib.py',(base/'lib.py').read_text()),('Initial sampler','gen.py',(base/'gen.py').read_text()),('Extra samples, scoring and judging','gen10.py',(base.parent/'kaggle_gen10.py').read_text()),('Execution vote and final ranking','v10.py',pipe),('Prepare initial samples','prepare.py',(base/'prepare.py').read_text())]:
        add('markdown','## '+title)
        add('code','%%writefile '+f+'\n'+s)
    add('code','''import prepare, v10
prepare.prepare()
v10.solve()
print("Output", Path("submission.csv").resolve())''')
    add("markdown",fill("0.9400",answers))
    nb=dest/(name+'.ipynb')
    nb.write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name="python3",display_name="Python 3",language="python"),language_info=dict(name="python"))),ensure_ascii=False,indent=1))
    with zipfile.ZipFile(nb.with_suffix(".zip"),"w",zipfile.ZIP_DEFLATED) as z:
        z.write(nb,nb.name)
        for p in keep: z.write(p,'runs/'+p.name)
    print(nb,nb.with_suffix(".zip").stat().st_size)
if __name__=="__main__": build()
