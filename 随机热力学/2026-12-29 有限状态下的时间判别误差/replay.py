"""Read-only replay of the state-count certificates."""
import json
import sys
import subprocess
from hashlib import sha256
from pathlib import Path
from arith import ROOT, UPSTREAM

SCRIPTS = ("lower.py","ring_check.py","budget.py","short_check.py","four.py",
           "universal.py","universal_audit.py","split.py","coefficient.py",
           "six.py","six_audit.py","six_movie.py","even.py",
           "eight_screen.py","eight.py","eight_audit.py","eight_movie.py",
           "fourth.py","fourth_movie.py","fourth_audit.py","fourth_rejected.py",
           "tie_break.py","长片结构/replay.py","有限片长/replay.py")


def manifest():
    def digest(p):
        b = p.read_bytes()
        if p.suffix not in {".pdf",".png"}:
            b = b.replace(b"\r\n",b"\n")
        return sha256(b).hexdigest()
    paths = [p for p in ROOT.iterdir() if p.is_file() and p.name!="replay.json" and
             (p.name==".gitattributes" or
              p.suffix in (".md",".py",".json",".csv",".tex",".pdf",".png",".svg"))]
    files = {p.name:digest(p) for p in sorted(paths)}
    for name in ["README.md","strengths.csv","activity.py","circle.py","optimal_jumps.tex"]:
        files["source/"+name] = digest(UPSTREAM/name)
    files["长片结构/replay.json"] = digest(ROOT/"长片结构"/"replay.json")
    files["有限片长/replay.json"] = digest(ROOT/"有限片长"/"replay.json")
    return files


def compare():
    a,b = manifest(),json.loads((ROOT/"replay.json").read_bytes())
    assert a==b,[k for k in set(a)|set(b) if a.get(k)!=b.get(k)]
    print(len(a),"hashes verified",flush=True)


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise RuntimeError("Use Python without -O or extra arguments.")
    compare()
    for p in SCRIPTS:
        print("Verifying",p,flush=True)
        subprocess.run([sys.executable,"-X","utf8","-B",p],cwd=ROOT,check=True)
    compare()
    print(len(SCRIPTS),"checks passed.",flush=True)
