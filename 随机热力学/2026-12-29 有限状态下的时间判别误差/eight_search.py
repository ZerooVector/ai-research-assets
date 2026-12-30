"""Optional floating searches. Recreate centers with --centers and contacts with --fit.
Use in a copy. This script writes both search input files, never called by replay.
Tested with NumPy 2.5.5 and SciPy 1.18.1, single-thread BLAS.
"""
from arith import ROOT
from eight_graph import graphs, Flow
from six_search import base
from scipy.optimize import minimize,LinearConstraint
import numpy as np
import json
import sys


def centers():
    results = []
    for graph,size in graphs():
        E,L,M,w,K,F,q = base(graph)
        y = np.rint(w*10**12).astype(np.int64).tolist()
        results.append(dict(cubic=float(F), raw=y, balance=float(np.max(abs((M@w)[1:])))))
    assert len(results)==50
    (ROOT/"eight_centers.json").write_text(json.dumps(results,indent=2)+"\n", encoding="utf8",newline="\n")


def fit(graph,w,K,L,order):
    # Optimizing the signed expression at a fixed order avoids any absolute value.
    d = np.zeros((56,28))
    a,b = np.array(graph).T
    ls = np.vstack((L[a],L[b+8]))
    for k,arr in enumerate(order):
        n = len(arr)
        d[(np.array(arr)+(0 if k<8 else 28))[:,None],arr] = np.sign(
            np.arange(n)[:,None]-np.arange(n)[None,:])
    def objective(t):
        z = w+K@t
        p = ls@z
        x = d@z/p
        r = x[:28]+x[28:]
        lam = np.tile(z*r,2)/p
        g = r*r+2*(lam@d-(lam*x)@ls)
        return -.75*z@r**2,-.75*g@K
    result = minimize(objective,np.zeros(20),jac=True,method="SLSQP",
                      constraints=[LinearConstraint(K,1e-8-w,np.inf)],
                      options={"ftol":3e-14,"maxiter":75})
    z = w+K@result.x
    return 1+result.fun,z,result.status


def contacts():
    data = json.loads((ROOT/"eight_screen.json").read_bytes())
    registry = graphs()
    fits = {}
    for i,row in enumerate(data["classes"]):
        keys = row.get("keys",[])
        if not keys:
            continue
        graph,size = registry[i]
        E,L,M,w,K,F,q = base(graph)
        info = Flow(graph)
        records = {}
        for code in keys:
            k = list(bytes.fromhex(code))
            loss,x,status = fit(graph,w,K,L,info.choose(k))
            records[code] = [round(float(loss),13),int(status),
                             np.rint(x*10**11).astype(np.int64).tolist()]
        print(i,len(keys),min(v[0] for v in records.values()),
              sum(v[1]!=0 for v in records.values()),flush=True)
        fits[str(i)] = records
    (ROOT/"eight_contacts.json").write_text(json.dumps(fits,separators=(",",":"))+"\n",
                                           encoding="utf8",newline="\n")


if __name__=="__main__":
    if sys.argv[1:]==["--centers"]:
        centers()
    elif sys.argv[1:]==["--fit"]:
        contacts()
    else:
        raise RuntimeError("Select --centers or --fit explicitly.")
