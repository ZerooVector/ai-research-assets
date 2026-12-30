"""Replay all local proofs without overwriting any results."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import subprocess

ROOT=Path(__file__).resolve().parent
SCRIPTS=["budget.py","crosscheck.py","witness.py"]


def manifest():
    result = {p.name:sha256(p.read_bytes() if p.suffix==".pdf"
                          else p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in sorted(ROOT.iterdir()) if p.suffix in (".md",".py",".json",".csv",".tex",".pdf")
            and p.name!="replay.json"}

    for path in ["../固定驱动/pivot.json","../固定驱动/extension.json","../固定驱动/extension_seeds.json",
                 "../固定驱动/pivot_check.py","../固定驱动/dual_input.json","../固定驱动/dual_search.py",
                 "../后续研究/check.py","../后续研究/activity.py","../后续研究/pair_search.py","../复现/verify.py"]:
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
