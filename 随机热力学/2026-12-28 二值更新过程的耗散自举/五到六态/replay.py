"""Replay all local proofs without overwriting any results."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import subprocess

ROOT=Path(__file__).resolve().parent
SCRIPTS=["supports.py","rotations.py","algebra.py"]

def manifest():
    result = {p.name:sha256(p.read_bytes() if p.suffix==".pdf"
                          else p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in sorted(ROOT.iterdir()) if p.suffix in (".md",".py",".json",".csv",".tex",".pdf")
            and p.name!="replay.json"}

    for path in ["../逐态改善/邻边.md","../逐态改善/单边二次项.md","../逐态改善/连通判据.md",
                 "../临界六阶/分量.md","../证明.md","../有限预算/README.md",
                 "../有限预算/four.json","../固定驱动/small.json","../固定驱动/任意图新界.md",
                 "../../2026-12-27 开放问题与几何随机化/17 隐藏状态与实现耗散/README_zh.md"]:
        result[path]=sha256((ROOT/path).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return result


def compare():
    wanted=json.loads((ROOT/"replay.json").read_bytes())
    if manifest()!=wanted:
        raise ArithmeticError("File set or content changed.")
    print(len(wanted),"hashes verified",flush=True)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError("no options")
    compare()
    for name in SCRIPTS:
        print("Verifying",name,flush=True)
        subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/name)],cwd=ROOT,check=True)
    compare()
    print(len(SCRIPTS),"checks passed.")
