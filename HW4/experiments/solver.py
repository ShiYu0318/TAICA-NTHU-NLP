# AI disclosure: OpenAI Codex assisted with implementation, testing and report writing.
# Sandbox and parsing adapted from the course starter:
# https://github.com/IKMLab/NTHU_Natural_Language_Processing/tree/main/2026/Assignments/Assignment4
import csv, json, re, textwrap, math, hashlib
from pathlib import Path
from collections import Counter
from wasi_python import run as run_in_sandbox

DATA_DIR = Path("data")
CACHE = Path("runs")
CACHE.mkdir(exist_ok=True)
def read_split(name, size):
    rows = [json.loads(line) for line in (DATA_DIR / (name+".jsonl")).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    assert len(rows) == len({r["task_id"] for r in rows}) == size
    return rows

train = read_split("train",103)
dev = read_split("dev",31)
test = read_split("test",600)
with (DATA_DIR/"sample_submission.csv").open(encoding="utf-8-sig") as f:
    ids = [r["task_id"] for r in csv.DictReader(f)]
lookup = {r["task_id"]:r for r in test}
assert len(ids)==len(set(ids))==len(test)
test = [lookup[i] for i in ids]

# %%
FENCED_CODE = re.compile(
    r"\x60{3}(?:python|py)?[ \t]*\n(.*?)(?:\n[ \t]*\x60{3}|\Z)",
    flags=re.DOTALL | re.IGNORECASE,
)


def clean_code(raw, row):
    # Extract a fenced answer, or use the plain response.
    snippets = FENCED_CODE.findall(raw) or [raw]
    for snippet in snippets:
        source = textwrap.dedent(snippet).strip()
        if re.search(rf"(?m)^def[ \t]+{re.escape(row['entry_point'])}\s*\(", source):
            return source + "\n"
    source = textwrap.dedent(snippets[0]).strip()
    if not source:
        return ""
    if not re.search(r"(?m)^def[ \t]+", source):
        signature = row["prompt"].split("Implement this Python function:\n")[-1].strip()
        source = signature + "\n" + textwrap.indent(source, "    ")
    return source + "\n"


ANSWER_RUNNER = """
import ast
import contextlib
import json
import sys

class Quiet:
    def write(self, text):
        return len(text)
    def flush(self):
        pass

def normalize(value):
    if type(value) in (list, tuple):
        return [normalize(item) for item in value]
    if type(value) in (set, frozenset):
        return sorted((normalize(item) for item in value),
                      key=lambda item: json.dumps(item, sort_keys=True))
    if type(value) is dict:
        return {key: normalize(item) for key, item in value.items()}
    return value

def run(payload):
    source, entry, args = payload
    namespace = {"__name__": "__submission__"}
    emit = sys.stdout.write
    dumps = json.dumps
    quiet = Quiet()
    outputs = []
    with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
        exec(compile(source, "<submission>", "exec", dont_inherit=True), namespace)
        candidate = namespace[entry]
        for arg in args:
            outputs.append(normalize(candidate(*ast.literal_eval(arg))))
    emit(dumps(outputs, ensure_ascii=True, allow_nan=False))

run(json.loads(sys.argv[1]))
"""


def collect_outputs(row, answer):
    if not answer:
        return []
    payload = json.dumps([answer, row["entry_point"], row["inputs"]], ensure_ascii=True)
    result = run_in_sandbox(
        ["-c", ANSWER_RUNNER, payload], deadline_s=2.0, fuel=1_000_000_000,
        memory_bytes=256 * 1024 * 1024, output_bytes=512 * 1024,
    )
    if result.exit_code != 0 or result.trapped or result.truncated:
        return []
    try:
        values = json.loads(result.stdout)
    except (ValueError, RecursionError):
        return []
    if type(values) is not list or len(values) != len(row["inputs"]):
        return []
    return values

DEV_RUNNER = """
import json
import sys

source, imports, tests = json.loads(sys.argv[1])
namespace = {"__name__": "__submission__"}
for statement in imports:
    exec(compile(statement, "<dev-import>", "exec", dont_inherit=True), namespace)
exec(compile(source, "<submission>", "exec", dont_inherit=True), namespace)
for test in tests:
    exec(compile(test, "<dev-test>", "exec", dont_inherit=True), namespace)
"""

DEV_RUNNER = textwrap.dedent(DEV_RUNNER)

def passes(row, source):
    payload = json.dumps([source,row.get("test_imports",[]),row["test_list"]])
    result = run_in_sandbox(["-c",DEV_RUNNER,payload],deadline_s=2.0,
                            fuel=100_000_000,memory_bytes=256*1024**2,output_bytes=512*1024)
    return result.exit_code==0 and not result.trapped and not result.truncated

assert passes(dev[0],dev[0]["code"])
assert not passes(dev[0],"raise ValueError")
assert collect_outputs(dict(entry_point="f",inputs=["(1,)","(3,)"]), "def f(x): return x+1")==[2,4]

# %%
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

# %%
MODEL_KEY = REV
model, tokenizer = load(snapshot_download(MODEL,revision=REV))
