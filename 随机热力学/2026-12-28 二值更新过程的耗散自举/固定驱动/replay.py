"""Replay all local proofs without overwriting any results."""
from hashlib import sha256
from pathlib import Path
import json
import sys
import subprocess

ROOT=Path(__file__).resolve().parent
SCRIPTS=["validation.py","closed_verify.py","rejected.py","networks.py","compare.py","levels.py","pivot_replay.py",
         "state_cap.py","trial_audit.py","extension.py"]


def manifest():
    result = {p.name:sha256(p.read_bytes() if p.suffix==".pdf"
                          else p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in sorted(ROOT.iterdir()) if p.suffix in (".md",".py",".json",".csv",".tex",".pdf")
            and p.name!="replay.json"}

    for path in ["../后续研究/split3.7_fine_quad_plain_640_5.json","../后续研究/split3.0_fine_quad_plain_320_16.json",
                 "../复现/verify.py","../后续研究/activity.py","../后续研究/pair_search.py","../临界六阶/bimodal.py","../后续研究/check.py","../后续研究/fine_quad_plain_960_16.json","../后续研究/上界/bounds.csv"]:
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
