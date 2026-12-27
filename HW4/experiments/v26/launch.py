from pathlib import Path
import sys,json
here=Path(__file__).resolve().parent
work=here.parents[1]/'runs/resume'
folder=work/'full26'
folder.mkdir(exist_ok=True)
base=work/'full20'
meta=json.loads((base/'kernel-metadata.json').read_text())
meta.update(id='shiyu0318/hw4-v26-calibrate',title='HW4 V26 Calibrate',is_private=True)
book=json.loads((base/'full.ipynb').read_text())
cells=book['cells']
cells[2]['source']=('%%writefile calibrate.py\n'+(here/'calibrate.py').read_text()).splitlines(True)
cells[3]['source']=['import calibrate,json\n','results=calibrate.calculate(json.loads(source.read_text()),"runs",replay=False)']
for c in cells[1:]:
    text=''.join(c['source'])
    compile(text.split('\n',1)[1] if text.startswith('%%writefile') else text,'run','exec')
sys.path.insert(0,str(here.parent/'final'))
import calibrate as b
rows=json.loads((work/'result12/runs/v12_cases.json').read_text())
for mode in ['reverse','cycle','check']:
    pairs=b.batches(rows,mode)
    assert all(p and t for k,items in pairs for p,t in items)
    print(mode,len(pairs),sum(len(t) for k,t in pairs),b.fingerprint(pairs)[:10])
(folder/'kernel-metadata.json').write_text(json.dumps(meta,indent=1))
(folder/'full.ipynb').write_text(json.dumps(book))
