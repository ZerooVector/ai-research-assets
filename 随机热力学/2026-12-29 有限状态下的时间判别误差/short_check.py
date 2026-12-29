"""Short but finite comparison. A lower certificate for every simple graph."""
from arith import F, ROOT, W, shown, emit
from lower import make
from ring_check import exact_ring
import json


def trial(x,n,atoms,k,cut):
    # First grid point at or above each target mid-quantile.
    indices = []
    for j in range(k):
        w = 0
        for i,p in atoms:
            w += p
            if 2*k*w>=(2*j+1)*W:
                indices.append(i)
                break
    assert len(set(indices))==k
    if k==1:
        return exact_ring(x,1,[(1,W)],cut)
    assert indices[0]<n<indices[-1]
    # Start with equal probabilities and correct the moment in exact arithmetic.
    weights = [W//k]*k
    weights[-1] += W-sum(weights)
    return exact_ring(x,n,list(zip(indices,weights)),cut)


def study(row):
    n,x,atoms = row["n"],F(row["x"]),row["atoms"]
    cut = 12 if x==F(1,8) else 9
    lb = make(x,row["slope"],36,cut,n,atoms)
    a,b = map(F,lb["interval_probability"])
    L = {v["N"]:F(v["error_floor"]) for v in lb["rows"]}
    cases = []
    for k in range(1,17):
        v = trial(x,n,atoms,k,cut)
        N = v["N"]
        gap = F(v["probability"][1])-a
        assert L[N]<F(v["probability"][1])
        if N>3:
            tol_low = shown(gap,gap,14)[1]
            tol_high = shown(L[N-1]-b,L[N-1]-b,14)[0]
            if F(tol_high)>F(tol_low):
                v["threshold"]=[tol_low,tol_high]
        cases.append(v)
        print(x,N,v.get("threshold"),v["probability"],flush=True)
    return dict(lower=lb,rings=cases)


if __name__=="__main__":
    data = [study(r) for r in json.loads((ROOT/"short_search.json").read_bytes())]
    assert [[z["N"] for z in d["rings"] if "threshold" in z] for d in data]==[
        list(range(5,16,2)),list(range(5,34,2))]
    emit("short_check.json",data)
