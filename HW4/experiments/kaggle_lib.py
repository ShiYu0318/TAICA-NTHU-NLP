# AI disclosure: OpenAI Codex and Anthropic Claude assisted with this code.
# Sandbox and parsing adapted from the course starter:
# https://github.com/IKMLab/NTHU_Natural_Language_Processing/tree/main/2026/Assignments/Assignment4
import csv, json, ast, re, textwrap, math, hashlib
from pathlib import Path
from collections import Counter
from wasi_python import run as run_in_sandbox

DATA_DIR = next(Path("/kaggle/input").rglob("test.jsonl")).parent
CACHE = Path("/kaggle/working/runs")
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

def canonical(v):
    # Bool is separate from numbers. The scorer treats 1 and 1.0 as equal.
    if isinstance(v,bool): return ("bool",v)
    if isinstance(v,list): return tuple(map(canonical,v))
    if isinstance(v,dict): return ("dict",tuple((k,canonical(v[k])) for k in sorted(v)))
    return v

def combine(rows,*runs):
    chosen, conflicts, failed = {}, [], []
    for r in rows:
        key = r["task_id"]
        options = [run[key]["outputs"] for run in runs if key in run and run[key]["outputs"]]
        if not options:
            failed.append(key)
            chosen[key] = []
            continue
        votes = Counter(map(canonical,options))
        if len(votes)>1: conflicts.append(key)
        chosen[key] = max(options,key=lambda v:votes[canonical(v)])
    print("Conflicts",len(conflicts),"unresolved execution failures",len(failed))
    return chosen,conflicts,failed

def publish(predictions,filename="submission.csv"):
    path = Path(filename)
    tmp = path.with_suffix(".csv.tmp")
    assert set(predictions)==set(ids)
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task_id","outputs"])
        for key in ids:
            vals = predictions[key]
            assert isinstance(vals,list) and len(vals)==len(lookup[key]["inputs"]),key
            writer.writerow([key,json.dumps(vals,allow_nan=False,ensure_ascii=True)])
    with tmp.open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["task_id"] for r in rows]==ids
    assert all(canonical(json.loads(r["outputs"]))==canonical(predictions[r["task_id"]]) for r in rows)
    tmp.replace(path)
    print(path,len(rows),"tasks",sum(len(v) for v in predictions.values()),"calls")
RULES = ("Solve the task with one general Python function using the exact signature. Follow the task wording "
         "literally for return type, ordering, ties and boundaries, even if the function name suggests otherwise. "
         "When the wording leaves the return format open, follow the conventions in the solved examples. "
         "Finish with a single ```python block holding only the function and its standard-library imports.")

def words(row):
    return set(re.findall("[a-z0-9]+", row["prompt"].lower()))
DF = Counter(t for r in train for t in words(r))
def neighbours(row, k):
    query = words(row)
    def score(r):
        w = words(r)
        return sum(math.log((1+len(train))/(1+DF[t]))**2 for t in sorted(w & query))/math.sqrt(len(w))
    pool = [r for r in train if r["task_id"] != row["task_id"]]
    return sorted(pool, key=score, reverse=True)[:k]

def calls(row):
    """Argument tuples only. For labelled tasks the expected values are dropped."""
    if "inputs" in row:
        return row["inputs"]
    out = []
    for t in row["test_list"]:
        for node in ast.walk(ast.parse(t)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == row["entry_point"]:
                out.append("("+"".join(ast.unparse(a)+"," for a in node.args)+")")
                break
    return out

def chat(row, shots):
    text = ""
    for r in reversed(neighbours(row, shots)):
        text += "### Solved example\n"+r["prompt"].strip()+"\n```python\n"+r["code"].strip()+"\n```\n"+r["test_list"][0]+"\n\n"
    shown = "\n".join(row["entry_point"]+c for c in calls(row))[:1200]
    text += "### Task\n"+row["prompt"].strip()+"\n\nIt will be called like this:\n"+shown
    return [dict(role="system", content=RULES), dict(role="user", content=text)]

def signature(v):
    """Vote key with a small float tolerance, so rounding noise does not split a cluster."""
    if isinstance(v, float):
        return int(v) if v.is_integer() and abs(v) < 1e15 else float(f"{v:.8g}")
    if isinstance(v, list): return tuple(map(signature, v))
    if isinstance(v, dict): return ("dict", tuple((k, signature(v[k])) for k in sorted(v)))
    return ("bool", v) if isinstance(v, bool) else v


import sys, time, subprocess
def labelled_outputs(row, source):
    return collect_outputs(dict(row, inputs=calls(row)), source)

def programs(rows, texts):
    return [clean_code(t.split("</think>")[-1], r) for r, t in zip(rows, texts, strict=True)]

def run_worker(name, jobs, model, **options):
    """Generate in a separate process, so GPU memory is released between models. Finished stages are reused."""
    out = CACHE/(name+".json")
    if not out.exists():
        spec = CACHE/(name+"_jobs.json")
        spec.write_text(json.dumps(dict(model=model, jobs=jobs, out=str(out), **options)))
        t0 = time.time()
        code = subprocess.run([sys.executable, "gen.py", str(spec)]).returncode
        print(name, "exit", code, "minutes", round((time.time()-t0)/60, 1), flush=True)
    return json.loads(out.read_text())
