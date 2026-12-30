"""Replay all local proofs without overwriting any results."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import subprocess

ROOT=Path(__file__).resolve().parent
SCRIPTS=["limits.py","../状态与跳数/budget.py","verify.py"]


def manifest():
    result = {p.name:sha256(p.read_bytes() if p.suffix==".pdf"
                          else p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in sorted(ROOT.iterdir()) if p.suffix in (".md",".py",".json",".csv",".tex",".pdf")
            and p.name!="replay.json"}

    fixed=("pivot_check.py","pivot_input.py","enlarge.py","search_small.py","path_search.py",
           "extension_seeds.json","extension.json","pivot.json","dual_check.py","dual_input.json","dual_levels.json",
           "双向网络.md","任意图新界.md")
    budget=("budget.py","budget.json","local_rate.py","fast.py","state.csv","jump.csv",
            "逐边余量.md","gate6e-06.json","close5e-06.json","close5.5e-06.json",
            "speed8.8e-08.json","speed1.2e-07.json","boost8e-08.json","boost9.6e-08.json")
    paths=["../固定驱动/"+n for n in fixed]+["../状态与跳数/"+n for n in budget]
    paths.extend("../状态与跳数/"+f.name for f in sorted((ROOT.parent/"状态与跳数").glob("net*.json")))
    for path in paths+["../后续研究/check.py","../后续研究/activity.py","../复现/verify.py"]:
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
