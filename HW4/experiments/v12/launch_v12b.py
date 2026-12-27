"""Prepare a private full run from the verified smoke test. Codex + Claude, HW4."""
import json
from pathlib import Path
here = Path(__file__).resolve().parent
work = here.parents[1] / 'runs/resume'
out = work/'full12'
out.mkdir(exist_ok=True)
book = json.loads(next((work/'v12orig').glob("*.ipynb")).read_text())
prefix = '''# Prepared by Codex from the Claude experiment. Use only the three selected models.
!nvidia-smi --query-gpu=name,memory.total --format=csv
%pip install -q vllm==0.35.0 wasi-python==0.1.8 wasmtime==51.0.0
import re, shutil
from pathlib import Path
root = next(Path("/kaggle/input").rglob("v12_cases.json")).parent
Path("runs").mkdir(exist_ok=True)
for f in root.glob("*.json"):
    if re.fullmatch(r"(?:(?:test|label)_(?:qwen0?|qwen3|coder)|extra2_qwen3?|extra3_coder|v11_coder_all|v12_likelihood_coder)(?:_jobs)?[.]json",f.name):
        shutil.copy(f, "runs")
assert len(list(Path("runs").glob("*.json"))) == 26
print(sorted(p.name for p in Path("runs").iterdir()))'''
sources=[prefix]
for name,src in [('lib','v12_lib'),('genall','v12b_genall'),('pipeline','v12b_pipeline')]:
    s=(work/'smoke'/f'{name}.py').read_text()
    if name!='lib': assert s.strip()==(here/f'{src}.py').read_text().strip()
    sources.append(f'%%writefile {name}.py\n'+s)
sources.append('import pipeline\npipeline.solve(n=8, settled=.85, seeds=4, hours=10.5)\nassert Path("summary.json").is_file()')
book.update(cells=[dict(cell_type='code',source=s.splitlines(True),outputs=[],metadata={},execution_count=None,id=f'full-{i}') for i,s in enumerate(sources)],metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}})
meta=json.loads((work/'v12orig/kernel-metadata.json').read_text())
meta.pop('id_no')
meta.update(id="shiyu0318/hw4-v12b-full", title="HW4 V12b Full", code_file='full.ipynb',kernel_sources=['shiyu0318/notebookdb29e7442d'],is_private=True)
(out/'kernel-metadata.json').write_text(json.dumps(meta,indent=2))
(out/'full.ipynb').write_text(json.dumps(book))
