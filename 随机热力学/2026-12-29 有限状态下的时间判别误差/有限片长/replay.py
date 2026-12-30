"""Verify the finite-duration proof inputs and run the standard-library certificates."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
SRC=ROOT.parents[1]/"2026-12-27 开放问题与几何随机化"/"16 活动受限时的最优时间判别"
SCRIPTS=("grid.py","boundary.py","movies.py","audit.py")


def manifest():
    def digest(p):
        return sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    a={p.name:digest(p) for p in sorted(ROOT.iterdir()) if p.is_file()
       and p.suffix in {".md",".json",".py"} and p.name!="replay.json"}
    for p in ["optimal_jumps.tex","circle.py"]:
        a["source/"+p]=digest(SRC/p)
    a["parent/arith.py"]=digest(ROOT.parent/"arith.py")
    return a


def compare():
    a,b=manifest(),json.loads((ROOT/"replay.json").read_bytes())
    assert a==b,[k for k in set(a)|set(b) if a.get(k)!=b.get(k)]
    print(len(a),"finite-duration hashes verified",flush=True)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise RuntimeError("Run without -O or arguments.")
    compare()
    for s in SCRIPTS:
        print("Verifying",s,flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8",s],cwd=ROOT,check=True)
    compare()
    print(len(SCRIPTS),"finite-duration checks passed.",flush=True)
