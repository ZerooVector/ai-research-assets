"""Replay all local proofs without overwriting any results."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import subprocess

ROOT=Path(__file__).resolve().parent
SCRIPTS=["ranks.py","counts.py","cancel.py","../严格改善/replay.py",
         "../任意图/series.py","../树与弦/algebra.py","../临界六阶/ratio.py",
         "../临界六阶/curve.py","../临界六阶/currents.py"]

def manifest():
    result = {p.name:sha256(p.read_bytes() if p.suffix==".pdf"
                          else p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in sorted(ROOT.iterdir()) if p.suffix in (".md",".py",".json",".csv",".tex",".pdf")
            and p.name!="replay.json"}

    for path in ["../逐态改善/邻边.md","../逐态改善/单边二次项.md","../逐态改善/连通判据.md",
                 "../临界六阶/临界曲线.md","../临界六阶/曲线复核.md","../临界六阶/极点比.md",
                 "../临界六阶/ratio.py","../临界六阶/ratio.json",
                 "../临界六阶/curve.py","../临界六阶/curve.json",
                 "../临界六阶/currents.py","../临界六阶/currents.json",
                 "../临界六阶/closed_interval.py","../证明.md","../树与弦/联合.md","../树与弦/跨边.md",
                 "../任意图/增广.md","../任意图/双速率.md","../任意图/README.md",
                 "../任意图/finite.py","../任意图/series.py","../任意图/series.json",
                 "../严格改善/replay.py","../严格改善/replay.json","../严格改善/budget.py",
                 "../树与弦/examples.py","../树与弦/algebra.py","../树与弦/algebra.json",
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
        subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/name)],cwd=(ROOT/name).parent,check=True)
    compare()
    print(len(SCRIPTS),"checks passed.")
