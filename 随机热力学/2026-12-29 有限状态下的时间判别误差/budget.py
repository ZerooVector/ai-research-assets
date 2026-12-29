"""Combine lower and upper bounds without estimating the unknown optimum."""
import json
from arith import F, ROOT, shown, emit


def build():
    result = []
    for low,high in zip(json.loads((ROOT/"lower.json").read_bytes()),
                        json.loads((ROOT/"ring_check.json").read_bytes()),strict=True):
        assert low["x"]==high["x"]
        x = F(low["x"])
        a,b = map(F,low["interval_probability"])
        Ngrid = low["input_points"]*2+1
        L = {r["N"]:F(r["error_floor"]) for r in low["rows"]}
        U = {r["N"]:F(r["probability"][1]) for r in high["rings"]}
        assert all(L[i]<=U[i] for i in U)
        assert all(F(r["first_floor"])<=L[r["N"]] for r in low["rows"])
        certified = []
        for n,p in U.items():
            if n==3:
                continue
            if L[n-1]>p:
                lo = shown(p-a,p-a,13)[1]
                hi = shown(L[n-1]-b,L[n-1]-b,13)[0]
                assert a<=p and b<L[n-1]
                certified.append(dict(N=n,weakest_lower_N_minus_1=str(L[n-1]),
                                      construction_upper=str(p),
                                      error_target_from=lo,error_target_below=hi if F(hi)>F(lo) else None))
        if x==F(1,2):
            assert L[4]-b>F(1,10000) and U[5]-a<F(1,10000)
            # The first certificate still overlaps at 6/7 and 8/9.
            assert L[6]<=U[7] and L[8]<=U[9]
        tol = [F(1,10**4),F(8,10**5),F(5,10**5),F(2,10**5),F(1,10**5),
               F(5,10**6),F(2,10**6),F(1,10**6),F(5,10**7)]
        summary = []
        for t in tol:
            assert b-a<t
            lower = max([2]+[n for n,p in L.items() if p-b>t])+1
            upper = min([Ngrid]+[n for n,p in U.items() if p-a<=t])
            assert lower<=upper
            summary.append(dict(eps=t,N=[lower,upper]))
        result.append(dict(x=x,levels=[dict(N=n,interval=shown(L[n],p,13),
                scaled_gap=shown((n-1)**2*(L[n]-b),(n-1)**2*(p-a),12)) for n,p in U.items()],
                strict_steps=certified,minimum_states=summary))
    return result


if __name__=="__main__":
    out = build()
    for r in out:
        print(r["x"],r["strict_steps"])
        print(r["minimum_states"])
    emit("budget.json",out)
