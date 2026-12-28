"""Cold replay. Copies only named inputs to a fresh owned temporary directory."""
import filecmp
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from hashlib import sha256

ROOT=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Assertions required.")
sources=["verify.py","independent.py","sensitivity.py","band.py","refine.py","upper.py","negative.py","plot.py"]
inputs=["levels.json","public_witness.json",*json.loads((ROOT/"levels.json").read_text()),
        *[f.name for f in sorted(ROOT.glob("spectral_160_[0-9]*.json"))]]
outputs=["new_witness.json","certified.csv","witness_bounds.csv","independent.json",
         "band.csv","spectral_band.csv","sensitivity.json","rejected.json","bounds.svg"]

def replay():
    tmp=ROOT/"tmp"
    tmp.mkdir(exist_ok=True)
    assert not tmp.is_symlink() and tmp.resolve().parent==ROOT
    work=Path(tempfile.mkdtemp(dir=tmp,prefix="proof_"))
    assert work.resolve().parent==tmp
    for name in sources+inputs:
        assert Path(name).name==name
        shutil.copyfile(ROOT/name,work/name)
    for script in ("refine","upper","verify","band","sensitivity","negative","independent","plot"):
        subprocess.run([sys.executable,"-B",script+".py"],cwd=work,check=True,stdout=subprocess.DEVNULL)
        print("OK",script,flush=True)
    assert sorted(i.name for i in work.iterdir())==sorted(sources+inputs+outputs)
    for name in outputs:
        assert filecmp.cmp(work/name,ROOT/name,shallow=False),name
    results={name:sha256((work/name).read_bytes()).hexdigest() for name in sources+inputs+outputs}
    size=sum((work/name).stat().st_size for name in results)
    for name,h in results.items():
        path=work/name
        assert not path.is_symlink() and path.resolve().parent==work and sha256(path.read_bytes()).hexdigest()==h
        path.unlink()
    work.rmdir()
    report=dict(python=sys.version.split()[0],sources=len(sources),inputs=len(inputs),
                byte_identical=outputs,deleted_files=len(results),deleted_bytes=size,sha256=results)
    (ROOT/"replay.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8",newline="\n")
    print("matched",len(outputs),"removed",len(results),size)
if __name__=="__main__":
    replay()
