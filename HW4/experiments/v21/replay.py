"""Offline replay of direct generation experiments. Run after watch.py collects the result."""
import sys,os,json,shutil
from pathlib import Path
root=Path(__file__).resolve().parents[2]
work=root/'runs/resume'
src=work/'result21'
dest=work/'replay21'
dest.mkdir(exist_ok=True)
for f in ('pipeline.py','genall.py','diversity.py'):
    shutil.copy(src/f,dest/f)
shutil.copy(root/'experiments/final/lib.py',dest/'lib.py')
if not (dest/'data').exists():(dest/'data').symlink_to(root/'data',target_is_directory=True)
cache=dest/'runs'
cache.mkdir(exist_ok=True)
for f in (src/'runs').glob('*.json'):
    if f.stem not in ('direct17_candidates','direct17_cases'):
        shutil.copy(f,cache/f.name)
os.chdir(dest)
sys.path.insert(0,str(dest))
import pipeline as p, diversity as d
actual=p.run_worker
def checked(name,jobs,**kw):
    saved=json.loads((cache/(name+'_jobs.json')).read_text())
    assert saved['jobs']==jobs and saved['model']==kw['model'],name
    return actual(name,jobs,**kw)
p.run_worker=d.run_worker=checked
d.driver(work/'result12/runs/v12_cases.json',restore=True)
for fname in ('direct17_candidates.json','direct17_cases.json'):
    assert json.loads((cache/fname).read_text())==json.loads((src/'runs'/fname).read_text()),fname
print('Verified all V21 generations, program outputs and rankings.')
