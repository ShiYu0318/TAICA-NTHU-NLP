"""Create an independent private revision experiment using verified V12b groups."""
from pathlib import Path
import json
here=Path(__file__).resolve().parent
work=here.parents[1]/'runs/resume'
out=work/'full16'
out.mkdir(exist_ok=True)
meta=json.loads((work/'full12/kernel-metadata.json').read_text())
meta.update(id='shiyu0318/hw4-v16-revision',title='HW4 V16 Revision',is_private=True)
book=json.loads((work/'full12/full.ipynb').read_text())
cells=book['cells']
def write(i,s):
    cells[i]['source']=s.splitlines(True)
write(0,'''# OpenAI Codex and Claude assisted with the experiment.
!nvidia-smi --query-gpu=name,memory.total --format=csv
%pip install -q vllm==0.35.0 wasi-python==0.1.8 wasmtime==51.0.0
from pathlib import Path
source=next(Path("/kaggle/input").rglob("v12_cases.json"))
print("Input groups located")''')
p=''.join(cells[2]['source'])
p=p.replace('    prompts = [prompt(j) for j in s["jobs"]]','''    prompts = [prompt(j) for j in s["jobs"]]
    cap=s["length"]-s["max_tokens"]-s.get("tail",0)-32
    print("TOKENS longest prompt",max(map(len,prompts)),"cap",cap,flush=True)
    prompts=[t if len(t)<=cap else t[:100]+t[-(cap-100):] for t in prompts]''')
write(2,p)
p=''.join(cells[3]['source']).replace("def run_worker(name, jobs, limit_hours=5","def run_worker(name, jobs, limit_hours=2.2")
write(3,p)
write(4,'%%writefile reconsider.py\n'+(here/'reconsider.py').read_text())
cells.append(dict(cell_type='code',metadata={},execution_count=None,outputs=[],id='full-5',source=['import reconsider\n','reconsider.run(source,hours=9.)']))
for c in cells:
    lines=c['source']
    if lines[0].startswith('%%writefile'):compile(''.join(lines[1:]),lines[0],'exec')
(out/'kernel-metadata.json').write_text(json.dumps(meta,indent=1))
(out/'full.ipynb').write_text(json.dumps(book))
