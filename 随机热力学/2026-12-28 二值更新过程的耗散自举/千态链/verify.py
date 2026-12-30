"""Reconstruct every generator from its independent rational parameters."""
import json
from pathlib import Path
import sys
from fractions import Fraction as Q

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"固定驱动"))
from pivot_check import check


def regenerate():
    saved=json.loads((ROOT/"seeds.json").read_bytes())
    assert len(saved)==4
    ans=[]
    for proposal,n,limit in zip(saved,(564,696,960,1360),(640,750,180,90),strict=True):
        print("Reconstructing",n,flush=True)
        pos=proposal["progress"]
        assert pos["nit"]==pos["limit"]==limit and "LIMIT" in pos["status"]
        item=proposal["proposal"]
        assert len(item["mass"])==n and item["to_U"]==[1,0]*((n-2)//2)
        x=check(item)
        assert x["dim_f"]==x["dim_r"]==n//2+1
        if ans:
            assert Q(ans[-1]["rate"][0])>Q(x["rate"][1])
            assert Q(ans[-1]["jumps"][1])<Q(x["jumps"][0])
        ans.append(x)
        print(n,x["rate"],x["jumps"],flush=True)
    return ans


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError("No options, no -O")
    seen=regenerate()
    assert json.loads((ROOT/"chains.json").read_bytes())==seen
    print("4 exact realizations checked.")
