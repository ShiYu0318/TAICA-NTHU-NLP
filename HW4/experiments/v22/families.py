"""Rebuild votes with a per-prompt breakdown from previously verified raw generations. Codex."""
from pathlib import Path
import os,json,sys
root=Path(__file__).resolve().parents[2]
base=root/'runs/resume'
os.chdir(base/'replay12')
sys.path.insert(0,str(Path.cwd()))
import pipeline as p
raw={}
old=p.tally
def track(k,runs,weights,top=6):
    votes=old(k,runs,weights,top)
    raw[k]={name:[dict(outputs=s['outputs'],**({'ok':s['ok']} if 'ok'in s else {})) for s in table.get(k,[])] for name,table in runs.items()}
    return votes
p.tally=track
exec(Path('verify.py').read_text())
(base/'families12.json').write_text(json.dumps(raw))
