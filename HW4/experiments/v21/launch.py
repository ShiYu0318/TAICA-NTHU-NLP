"""Reuse the two complete V17 stages, generate the missing Coder and rerank.
OpenAI Codex, original V12b inference utilities by Claude.
"""
from pathlib import Path
import json,sys
here=Path(__file__).resolve().parent
work=here.parents[1]/'runs/resume'
out=work/'full21';out.mkdir(exist_ok=True)
meta=json.loads((work/'full17/kernel-metadata.json').read_text())
meta.update(id='shiyu0318/hw4-v21-complete',title='HW4 V21 Complete',kernel_sources=['shiyu0318/hw4-v12b-full','shiyu0318/hw4-v17-diversity'],is_private=True)
book=json.loads((work/'full17/full.ipynb').read_text())
cells=book['cells']
cells[0]['source']+=[x+'\n' for x in '''
import shutil
old=next(Path("/kaggle/input").rglob("direct17_nine.json")).parent
Path("runs").mkdir(exist_ok=True)
for prefix in ("direct17_eight","direct17_nine"):
    for suffix in (".json","_jobs.json"):
        shutil.copy(old/(prefix+suffix),"runs")
'''.splitlines()]
stage=(here.parent/'v17/diversity.py').read_text().replace("if not enough('direct17_'+name,2.8):continue","if not enough('direct17_'+name,1.25):continue")
stage=stage.replace("limit_hours=2.7","limit_hours=1.35").replace("if not enough('v12_wording_'+str(seed),2.1)","if not enough('v12_wording_'+str(seed),1.6)")
stage=stage.replace("if restore:raise\n            log('Failed generation'","if restore or name=='code':raise\n            log('Failed generation'")
cells[4]['source']=('%%writefile diversity.py\n'+stage).splitlines(True)
hours=float(sys.argv[1])
cells[5]['source']=['import diversity\n',f'diversity.driver(source,hours={hours})']
for c in cells:
    lines=c['source']
    if lines[0].startswith('%%writefile'):compile(''.join(lines[1:]),lines[0],'exec')
(out/'kernel-metadata.json').write_text(json.dumps(meta,indent=1))
(out/'full.ipynb').write_text(json.dumps(book))
