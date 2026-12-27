"""Build the assignment notebook, report and ZIP from measured results. Usage: python build.py results.json OUT_DIR
results.json: public score, summary.json of the final run, labelled counts. The report template is only filled after 'Answer:'."""
import json, re, sys, zipfile
from pathlib import Path
R = json.loads(Path(sys.argv[1]).read_text())
OUT = Path(sys.argv[2]); OUT.mkdir(exist_ok=True, parents=True)
NAME = "NLP_HW4_NCU_114502540"
SAMPLE, CACHE = Path(R["sample"]), Path(R["cache"])
lib = Path(__file__).with_name("v12_lib.py").read_text()
lib = re.sub(r"DATA_DIR = .*", 'DATA_DIR = next((p.parent for root in ("/kaggle/input", "data", ".") if Path(root).exists() for p in Path(root).rglob("test.jsonl")), None)', lib)
lib = re.sub(r"CACHE = .*", 'CACHE = Path("runs").resolve()', lib)
final, passes = R["final"], R["passes"]
answers = [
f"""All three models are used for inference only. The system draws many programs per task, runs them in the course's WASI sandbox on the supplied test inputs, groups programs that return the same outputs, and then decides between the groups.

**Candidates.** Every prompt contains the three most similar training tasks (squared inverse-document-frequency overlap), except one zero-shot setting that adds variety. Qwen3.5-9B reasons before it answers, with and without examples. Qwen3-8B reasons with examples. Qwen2.5-Coder-7B-Instruct uses three formats: chat, the original [MBPP prompt](https://arxiv.org/abs/2108.07732), and a plain source file, with eight samples per format and task. One fixed template shows the test arguments as calls, so the model can see parameter types. It is the same for every task.

**Repair.** If a program produces no usable output, I run it once more with common imports added and with iterators and regex matches converted to JSON values.

**Vote.** A configuration's weight is the log-odds of its accuracy on labelled train and dev tasks. n samples count as sqrt(n), at most 2, because repeated samples are correlated. This follows [MBR-Exec](https://arxiv.org/abs/2204.11454) and [DOCE](https://arxiv.org/abs/2408.13745).

**Ranking.** Tasks whose best group has less than 85% of the vote get two more signals. (1) Judges see the calls where candidates disagree and name the output that fits. Qwen3.5-9B answers two prompts, one about the wording and one about what the author's reference would return. Qwen3-8B answers the wording prompt as a second opinion. {passes} passes with shuffled option order are averaged. (2) The coder scores each candidate output as the right-hand side of an assert after solved training examples. A conditional logit fitted on labelled tasks combines vote share, judge and likelihood. No test task has its own hint or rule.""",
f"""I compared both approaches on the 31 dev tasks with Qwen3.5-0.8B, which is small enough to train under the rules.

| 0.8B model | Dev tasks solved | Against zero-shot |
| --- | --- | --- |
| Zero-shot | 12/31 | |
| One retrieved example | 10/31 | 3 gained, 5 lost |
| LoRA | 3/31 | 0 gained, 9 lost |

LoRA used rank 8 on the last eight layers, 51 updates, batch size 2 and learning rate 0.0001. In-context learning beat fine-tuning here, but neither beat the zero-shot model. With 103 training programs, the adapter mostly damaged output format: only 19 of 31 tuned answers parsed as Python. This is one seed and one setup, so it does not show that fine-tuning cannot work.

Prompt format mattered more for larger frozen models. On 131 labelled tasks, Qwen2.5-Coder-7B-Instruct had at least one correct program among eight for 88.5% of tasks with chat examples. The plain-file format was weaker alone (63.9% against 74.5% per sample), yet together with the 9B samples it covered 92.4% of tasks, against 90.8% for chat. Different formats make different mistakes, so I kept all three.""",
"""With the 0.8B model, greedy decoding solved 12 of 31 dev tasks and temperature 0.65 solved 9 (0 gained, 3 lost). A single random sample was worse. Sampling helps once several programs can vote: on 131 labelled tasks, one 7B chat sample at temperature 0.7 was right 74.5% of the time and the vote of eight was right 77.1%. I did not test beam search. Beams tend to be near-duplicates, which gives an execution vote little to separate.

More samples of the same kind stopped helping. Adding up to five reasoning samples and eight coder samples per disputed task moved the labelled vote from 105 to 102 of 134. What helped was a better decision between candidates, described next.""",
f"""**What each step added.** Public scores of the submissions that follow the rules:

{R["table"]}

The same candidates gained 2.0 points (V7 to V8) and 1.5 points (V10) from the judge. V10's fitted choice by labelled tasks left the judge out by one task, so I chose the judge version from the V8 evidence. That is a manual decision, and the public score then agreed with it.

The judge did not always help. V11 replaced Qwen3-8B with the base model Qwen2.5-Coder-7B. More labelled tasks had a correct candidate (123 against 116 of 131), but the public score was 0.9250 without a judge, 0.9250 with two passes of a 4-bit judge, and 0.9300 with four. More candidates also mean more wrong options to reject. The final version returns to the V10 models, keeps the extra coder formats, and runs the judges in half precision. I fixed its signals before the run.

**Labelled results of the final system.** {R["labelled"]}

**Error analysis.** On labelled tasks, most remaining errors come from descriptions that do not determine the reference output: a cylinder area computed with 3.1415, an adverb position returned as the string `0-7: Clearly`, or a list where the reference returns a tuple of lists. Neither voting nor the judge can recover an answer that no candidate contains. A smaller group were correct programs without `import re` or `import math`, which the repair step now handles.

**Limits.** The labelled tasks choose prompt formats, weights and the model set, so labelled numbers are optimistic. The judge often reaches its token limit. It is then asked to answer at once.

**Discarded submissions.** My earlier submissions (public 0.9000 to 0.9250) used hints written after reading individual test tasks. The TAs later clarified that this is not allowed. I dropped them. The final system shares no hints, rules or outputs with those versions.

**Reproducing.** The run was split into stages because of Kaggle's time limits: first samples, extra formats, likelihoods, and one stage per judge pass. Every stage is stored in `runs/`, which is included in the ZIP. With this cache the notebook repeats extraction, execution, voting and ranking on a CPU in about 15 minutes. Without it, the notebook generates everything again on two T4 GPUs over more than one session, and sampling may change some answers. The cache also holds a second round of reasoning and coder samples for disputed tasks, which a run without the cache does not draw.""",
"""OpenAI Codex and Anthropic Claude wrote most of the code, ran and monitored experiments, searched the literature, helped with the error analysis and drafted this report. Neither was called by the pipeline, and no external API or extra training data was used. In the discarded submissions, Codex also wrote test-specific hints. None of that remains here. The sandbox, code extraction and report template come from the [course starter](https://github.com/IKMLab/NTHU_Natural_Language_Processing/tree/main/2026/Assignments/Assignment4).""",
]
template = "".join(json.loads(SAMPLE.read_text())["cells"][-1]["source"])
models = "Qwen/Qwen3.5-9B, Qwen/Qwen3-8B, Qwen/Qwen2.5-Coder-7B-Instruct (7.6B parameters). Qwen/Qwen3.5-0.8B appears only in the comparison experiments, not in the final system."
report = template.replace("Kaggle username: ", "Kaggle username: shiyu0318").replace("public leaderboard score:", "public leaderboard score: "+R["public"]).replace("Language Model List: ", "Language Model List: "+models)
parts = report.split("Answer:")
assert len(parts) == 6
report = parts[0]+"".join("Answer: "+a+rest for a, rest in zip(answers, parts[1:]))
# The template must survive unchanged once the filled-in text is removed.
check = report
for a in answers: check = check.replace("Answer: "+a, "Answer:", 1)
check = check.replace("shiyu0318", "", 1).replace("score: "+R["public"], "score:", 1).replace(models, "", 1)
assert check == template, "template changed"

cells = []
def md(t): cells.append(dict(cell_type="markdown", metadata={}, source=t))
def code(t): cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=t.strip()))
md("""# Code generation by execution voting and judging

Runs on Kaggle with two T4 GPUs. Attach the [competition data](https://www.kaggle.com/competitions/nthu-nlp-2026-assignment-4-code-generation/data), or put it in `data/` beside this notebook. Keep the supplied `runs/` folder beside the notebook to reuse the generations. A CPU is enough in that case. Remove `runs/` to generate from scratch.""")
code("""# AI disclosure: OpenAI Codex and Anthropic Claude assisted with this notebook.
import importlib.util, subprocess, sys
from pathlib import Path
packages = ["wasi-python==0.1.8", "wasmtime==51.0.0", "numpy", "scipy"]
if not list(Path("runs").glob("v12_*.json")): packages.append("vllm==0.35.0")  # Only needed to generate.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)""")
md("## Data, sandbox, retrieval and prompts"); code("%%writefile lib.py\n"+lib)
md("## Generation worker\n\nEach stage runs in its own process, so GPU memory is released between models."); code("%%writefile genall.py\n"+Path(__file__).with_name("v12b_genall.py").read_text())
md("## Candidates, vote, judges and ranking"); code("%%writefile pipeline.py\n"+Path(__file__).with_name("v12b_pipeline.py").read_text())
md("## Run and write submission.csv"); code(f"import pipeline\nready = any(Path(\"runs\").glob(\"v12_wording_*.json\"))  # With the cache, only finished judge passes are used.\npipeline.solve(seeds={R['seeds']}, hours=0 if ready else 10.5)\nprint(open(\"submission.csv\").read()[:300])")
md(report)
md("## Appendix: 0.8B comparison\n\nThese experiments support questions 2 and 3. They ran on Apple silicon with MLX, are off by default and do not affect the submission.")
code(Path(R["comparison"]).read_text())
for i, c in enumerate(cells): c["id"] = f"cell-{i:02d}"
book = dict(cells=cells, nbformat=4, nbformat_minor=5, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"), language_info=dict(name="python")))
nb = OUT/(NAME+".ipynb")
nb.write_text(json.dumps(book, ensure_ascii=False, indent=1))
keep = [f for f in sorted(CACHE.glob("*.json")) if f.name.split("_")[0] in ("label", "test", "extra2", "extra3", "v11", "v12") and not re.search("mimo|cases|judges|qwenbase|v11_likelihood|(v11|v12)_.*_jobs", f.name)]
with zipfile.ZipFile(OUT/(NAME+".zip"), "w", zipfile.ZIP_DEFLATED) as z:
    z.write(nb, nb.name)
    for f in keep: z.write(f, "runs/"+f.name)
with zipfile.ZipFile(OUT/(NAME+".zip")) as z: assert z.testzip() is None
print("cells", len(cells), "cache files", [f.name for f in keep], "zip MB", round((OUT/(NAME+".zip")).stat().st_size/1e6, 1))
