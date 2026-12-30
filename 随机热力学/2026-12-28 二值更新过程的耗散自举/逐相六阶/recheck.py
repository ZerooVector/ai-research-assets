"""Independent rational tests of the edge identities including equal-potential edges."""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parent


def mv(M,y):
    return [sum(a*b for a,b in zip(r,y,strict=True)) for r in M]


def validate(source):
    n=len(source["x"])
    A=[list(map(Q,r)) for r in source["A"]]
    x=list(map(Q,source["x"]))
    h=[list(map(Q,r)) for r in source["h"]]
    f=[mv(A,t) for t in h]
    assert f==[list(map(Q,r)) for r in source["f"]]
    assert sum(a*b for a,b in zip(h[0],f[1]))==3
    root=Q(source["sqrt_d"])
    assert [[root*(1+s*u) for u in x] for s in (-1,1)]==h
    ed=[(i,j,Q(c)) for i,j,c in source["edges"]]
    X=x+[-1,1]
    k=min((X[i]-X[j])**2 for i,j,c in ed if X[i]!=X[j])/8
    z=[Q(0) for i in x];V=[root*(1-u*u) for u in x]
    y=[a*b for a,b in zip(V,x)]
    q1=z[:];q2=z[:];extra=z[:];drift=z[:]
    H=[z[:] for i in x]
    for a,b,c in ed:
        assert c>0
        for i,j in [(a,b),(b,a)]:
            if i>=n:continue
            l=X[j]-X[i]
            H[i][i]+=c
            if j<n:H[i][j]-=c
            drift[i]+=c*l
            q1[i]+=c*l*l/2
            q2[i]+=c*l*l*(3*X[i]+l)/2+c*k*l
            extra[i]+=c*l**3/4
    assert not any(drift)
    assert H==[[t*root*root for t in r] for r in A]
    assert mv(A,V)==[2*u/root for u in q1] and mv(A,y)==[2*u/root for u in q2]
    # Every complementary pair's mass contribution is >= c*k*Delta^2*|3(xi+xj)/2|.
    # Even when the midpoint is zero, the deviation is at least |Delta|/3.
    g=sum(c*k*(X[i]-X[j])**2*max(3*abs(X[i]+X[j])/2,abs(X[i]-X[j])/3)
          for i,j,c in ed if X[i]!=X[j])
    assert g>0
    return {"case":source["case"],"kappa":str(k),"midpoint_defect":list(map(str,extra)),
            "fast_lower":str(Q(512,729)*g)}


def audit():
    table=json.loads((ROOT/"rotation.json").read_bytes())
    out=[]
    for row in table:
        result=validate(row["source"])
        pred=row["limiting_sum"]
        # In the series example the rational sum is exact, so the rounded-down
        # decimal is strictly below it. Tighten via direction of each term.
        if result["case"]=="series":
            assert Q(pred["fast_abs"][0])<Q(result["fast_lower"])<Q(pred["fast_abs"][1])
        else:
            assert Q(result["fast_lower"])<Q(pred["fast_abs"][0])
        total=[sum(Q(e["change_per_s2"][i]) for e in row["trials"]) for i in range(2)]
        assert 0<total[0]<=Q(row["tested_sum"][1]) and total[1]>=Q(row["tested_sum"][0])
        out.append(result)
    graphs=json.loads((ROOT/"real.json").read_bytes())
    checks=0
    for g in graphs:
        for row in g["physical"]:
            a=Q(row["a"]);gain=row["extra_saving_per_a6"]
            for kind in ["new","old"]:
                m=row[kind];N=m["full_states"]-1;cost=list(map(Q,m["cost"]))
                assert N==len(m["S"])==m["recurrences"] and cost[0]>0
                assert m["a"]==row["a"]
                for i in range(N):
                    for j in range(N):
                        if i!=j:assert Q(m["S"][i][j][0])>0
                        else:assert Q(m["S"][i][j][1])<0
                for what in ("alpha","exitflow","mu"):
                    assert len(m[what])==N
                    assert sum(Q(p[0]) for p in m[what])<=1<=sum(Q(p[1]) for p in m[what])
                checks+=N
            new,old=row["new"],row["old"]
            assert new["full_states"]==old["full_states"]+1
            lo=(Q(old["cost"][0])-Q(new["cost"][1]))/a**6
            hi=(Q(old["cost"][1])-Q(new["cost"][0]))/a**6
            assert lo>0 and hi>=Q(gain[0])>0 and Q(gain[1])>=lo
    assert len(graphs)==len(table)==6 and checks==256
    return {"rational_tests":out,"recurrences":checks}


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):raise RuntimeError("flags")
    text=json.dumps(audit(),indent=2)+"\n"
    p=ROOT/"recheck.json"
    if sys.argv[1:]:p.write_text(text,encoding="utf8",newline="\n")
    assert p.read_text(encoding="utf8")==text
    print("Independent rational checks passed.")
