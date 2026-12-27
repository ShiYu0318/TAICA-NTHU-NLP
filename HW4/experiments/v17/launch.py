from pathlib import Path
import json
here=Path(__file__).resolve().parent
work=here.parents[1]/'runs/resume'
out=work/'full17'
out.mkdir(exist_ok=True)
meta=json.loads((work/'full16/kernel-metadata.json').read_text())
meta.update(id='shiyu0318/hw4-v17-diversity',title='HW4 V17 Diversity',kernel_sources=['shiyu0318/hw4-v12b-full'],is_private=True)
book=json.loads((work/'full16/full.ipynb').read_text())
cells=book['cells']
cells[4]['source']=('%%writefile diversity.py\n'+(here/'diversity.py').read_text()).splitlines(True)
cells[5]['source']=['import diversity\n','diversity.driver(source)']
for c in cells:
    lines=c['source']
    if lines[0].startswith('%%writefile'):compile(''.join(lines[1:]),lines[0],'exec')
(out/'kernel-metadata.json').write_text(json.dumps(meta,indent=1))
(out/'full.ipynb').write_text(json.dumps(book))
