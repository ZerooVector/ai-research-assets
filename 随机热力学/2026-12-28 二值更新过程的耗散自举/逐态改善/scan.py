"""Exact tests for the directed edge conditions. No floating point."""
import json
import sys
from pathlib import Path
from fractions import Fraction as Q

ROOT = Path(__file__).resolve().parent
FILES = ["有限预算/four.json","固定驱动/small.json","固定驱动/large.json","千态链/chains.json"]


def mul(*args):
    a = b = Q(1)
    for lo,hi in args:
        assert 0 < lo <= hi
        a *= lo
        b *= hi
    return a,b


def disjoint(a,b):
    return max(b[0]-a[1],a[0]-b[1]) / max(a[1], b[1])


def down(x):
    return str(x.numerator*10**30//x.denominator)


def scan(row,exact):
    mu,alpha,delta = [[tuple(map(Q,p)) for p in row[k]] for k in ("mu","alpha","delta")]
    n=len(mu)
    if exact:
        gen=row["generator"]
        P=[mul(mu[i],tuple(map(Q,gen[i+1][i+2])),(Q(40,21),)*2) for i in range(n-1)]
        N=[mul(mu[i+1],tuple(map(Q,gen[i+2][i+1])),(Q(40,21),)*2) for i in range(n-1)]
    else:
        P,N = [[tuple(map(Q,p)) for p in row[k]] for k in ("P","N")]
    assert [len(c) for c in (alpha,delta,P,N)]==[n,n,n-1,n-1]
    tests=[]
    for i in range(n-1):
        j=i+1
        aff=disjoint(mul(alpha[i],P[i],delta[j]),mul(alpha[j],N[i],delta[i]))
        swap_a=disjoint(mul(delta[i],mu[j]),mul(alpha[j],mu[i]))
        swap_b=disjoint(mul(alpha[i],mu[j]),mul(delta[j],mu[i]))
        tests.append((aff,swap_a,swap_b))
    best=max(range(n-1),key=lambda i:min(tests[i][0],max(tests[i][1:])))
    return {"states":n+1,"edges":n-1,"all_active":all(t[0]>0 for t in tests),
            "broken":sum(t[0]>0 and max(t[1:])>0 for t in tests),
            "best_i":best+1,"minimum_affinity_separation":down(min(t[0] for t in tests)),
            "relative_lower_bounds_1e-30":[[down(v) for v in t] for t in tests]}


def main():
    results={}
    for f in FILES:
        j=json.loads((ROOT.parent/f).read_bytes())
        exact="four.json" in f
        results[f]=[scan(row,exact) for row in ([j["network"]] if exact else j)]
    s=json.dumps(results,ensure_ascii=False,separators=(",",":"))+"\n"
    p=ROOT/"scan.json"
    if sys.argv[1:]==["--write"]:
        p.write_text(s,encoding="utf8",newline="\n")
    else:
        assert not sys.argv[1:] and s==p.read_text(encoding="utf8")
    all_rows=sum(results.values(),[])
    for r in all_rows:
        print(r["states"],r["broken"],r["edges"],r["best_i"],r["minimum_affinity_separation"])
    print(len(all_rows),sum(r["edges"] for r in all_rows),sum(r["broken"] for r in all_rows))
    assert all(r["broken"]>0 for r in all_rows)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("asserts required")
    main()
