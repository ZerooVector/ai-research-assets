"""Compute exclusions at the new costs with no floating point rounding."""
import json
import sys
from pathlib import Path
from fractions import Fraction as Q

ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/"固定驱动"
OTHER=ROOT.parent/"状态与跳数"
sys.path.insert(0,str(OLD))
from dual_check import prove

C=Q(7,20)
CAP=Q("2.711226868121")


def read(p):
    return json.loads(p.read_bytes(),parse_float=Q)


def floor(x,n):
    k,t=divmod(x*10**n//1,10**n)
    return f"{k}.{t:0{n}d}"


def table():
    a=read(OLD/"dual_levels.json")["test750.json"]
    b=read(OTHER/"budget.json")
    L=Q(a["rate"])
    assert L>Q("2.711188451701")
    header=("total_states,cost_cap,fwd_dim,rev_dim,actual_jumps_floor,"
            "necessary_states,necessary_internal_jumps_above,exit_rate_above,"
            "state_test,jump_test,gap_above_lower_ceiling")
    rows=[header]
    def best(tests,u):
        return max(((Q(t["rate"])-u)/(C*Q(t["fee"])),k) for k,t in tests.items())
    for x in read(ROOT/"chains.json"):
        v=Q(x["rate"][1])
        u=Q(-(-v*10**12//1),10**12)
        assert L<Q(x["rate"][0])<v<u<=CAP
        t,k=best({s:r for s,r in b["states"].items() if r["partitioned"]},u)
        j,w=best(b["jumps"],u)
        assert t.denominator!=1
        N=t//1+3
        r=b["states"][k]
        assert Q(r["rate"])-C*Q(r["fee"])*(N-3)>u
        vj=Q(x["jumps"][0])
        assert N<=x["states"] and vj>j>Q(floor(j,4))
        assert (j+1)*21/40>Q(floor((j+1)*21/40,6))
        rows.append(",".join(map(str,(x["states"],floor(u,12),x["dim_f"],x["dim_r"],
            floor(vj,3),N,floor(j,4),floor((j+1)*21/40,6),k,w,
            floor(u-Q("2.711188451701"),12)))))
    return "\n".join(rows)+"\n"


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError("No options, no -O")
    r=prove(read(OLD/"dual_input.json")["test750.json"],Q("5e-7"))
    assert r==read(OLD/"dual_levels.json")["test750.json"]
    t=table()
    assert (ROOT/"limits.csv").read_text(encoding="utf8")==t
    print(t)
