"""Replay the finished notebook in an empty directory with the four competition files."""
from pathlib import Path
import sys, os, tempfile, json, zipfile, hashlib
hw=Path(__file__).resolve().parents[2]
if not __debug__:
    sys.exit("Run without -O to enable notebook checks.")
package=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else hw/'NLP_HW4_NCU_114502540.zip'
reference=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else hw/'submission.csv'
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    with zipfile.ZipFile(package) as z:
        assert z.testzip() is None
        assert [p for p in z.namelist() if p.endswith('.ipynb')]==[package.stem+'.ipynb']
        assert all(p==package.stem+'.ipynb' or (p.startswith("runs/") and p.endswith(".json")) for p in z.namelist())
        z.extractall()
    Path('data').symlink_to(hw/'data',target_is_directory=True)
    sys.path.insert(0,tmp)
    ns={"__name__":"__main__"}
    for i,c in enumerate(json.loads(Path(package.stem+'.ipynb').read_text())['cells']):
        if c['cell_type']!='code':continue
        src=''.join(c['source'])
        if src.startswith('%%writefile '):
            filename,code=src.split('\n',1)
            Path(filename.split()[1]).write_text(code)
        else:exec(compile(src,'cell'+str(i),'exec'),ns)
    assert Path("submission.csv").read_bytes()==reference.read_bytes()
    print("BYTE MATCH",hashlib.sha256(reference.read_bytes()).hexdigest())
    os.chdir(hw)
