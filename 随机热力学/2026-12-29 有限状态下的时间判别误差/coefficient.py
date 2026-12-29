"""Independent checks for the coefficient in the weighted Taylor remainder.
Read the public inputs, reconstruct C, and recompute all probability floors
using direct, shorter series. The output is deliberately independent of
the large integer convolution in lower.py.
"""
import csv
import json
from fractions import Fraction as F
from pathlib import Path
from functools import cache


if not __debug__:
    raise RuntimeError("Assertions required.")
ROOT=Path(__file__).resolve().parent
S=10**25
W=10**19
UNIT=10**16


def ceil(x):
    return -((-x)//1)


@cache
def series(t):
    """exp(t) for 0 <= t <= 8, bounded by exact 84-term arithmetic."""
    assert 0<=t<=8
    term=total=F(1)
    for k in range(1,85):
        term*=t/k
        total+=term
    return total,total+term*t/(85-t)


def enclosure(row,atoms):
    n=row["n"]
    x=F(row["x"])
    up=series(F(1,n))
    step=ceil(S/up[0])
    assert step==ceil(S/up[1])
    # Evaluate only the needed upper endpoints of the exp recurrence.
    z=S
    last=0
    moments=0
    for i,w in atoms:
        assert i>last
        for k in range(last,i):
            z=ceil(F(z*step,S))
        last=i
        moments+=w*ceil(F(2*S*S*z,S*S+z*z))
    assert sum(w for i,w in atoms)==W
    C=x*(1+F(moments,W*S))
    a,b=series(C)
    # Match the outward-rounded values actually used by the main verifier.
    assert a*S//1==b*S//1 and S/a//1==S/b//1
    shift=C*C/(F(a*S//1,S)-1-C)
    fac=F(S/b//1,S)/(shift+2*x)
    assert 0<shift<2 and 0<fac<=1/b/(C*C/(a-1-C)+2*x)
    left,right=map(F,row["resolvent_shift"])
    assert left<=shift<=right and left==F(shift*UNIT//1,UNIT)
    assert F(row["tangent"]["max_c"])>=C
    base_lo,base_hi=map(F,row["tangent"]["refined"])
    verified=0
    for r in row["rows"]:
        cost=row["half_costs"]
        N=r["N"]
        min_cost=min(cost[k]+cost[N-1-k] for k in range(N))
        addition=fac*x*x*min_cost/(2*S)
        assert F(r["improvement"])<=addition<F(r["improvement"])+F(1,10**17)
        # This checks compatibility of displayed lower bounds, not a replacement
        # of the unrounded supporting line in lower.py.
        lower=F(r["error_floor"])
        assert lower<=(base_hi+addition)/2 and lower+F(1,UNIT)>(base_lo+addition)/2
        verified+=1
    return (str(x),verified,str(shift*UNIT//1),str(fac*UNIT//1))


def run():
    path=ROOT.parent/"2026-12-27 开放问题与几何随机化"/"16 活动受限时的最优时间判别"
    with (path/"strengths.csv").open(encoding="utf8") as s:
        table=list(csv.DictReader(s))
    rows=[]
    for row in json.loads((ROOT/"lower.json").read_bytes()):
        x=F(row["x"])
        a=[(int(F(v["half_jump_entropy"])*1024),round(F(v["probability_mass"])*W))
           for v in table if F(v["mean_jump_count"])==x]
        a[-1]=(a[-1][0],W-sum(w for i,w in a[:-1]))
        rows.append(enclosure(row,a))
    for row,p in zip(json.loads((ROOT/"short_check.json").read_bytes()),
                     json.loads((ROOT/"short_search.json").read_bytes()),strict=True):
        rows.append(enclosure(row["lower"],p["atoms"]))
    assert sum(v[1] for v in rows)==194
    print("Weighted Taylor coefficient checks",rows)


if __name__=="__main__":
    run()
