"""Continuation to larger witnesses. Verification is independent."""
from pathlib import Path
import sys
import json
import time
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import eigh_tridiagonal
from enlarge import seed, encode, chart, obj, pack
import path_search


def main():
    path_search.eigh_tridiagonal = lambda d,e,lapack_driver: eigh_tridiagonal(d,e,lapack_driver="stevd")
    rec = json.loads(Path(sys.argv[1]).read_bytes())
    if isinstance(rec,list):
        rec = rec[-1]
    out = Path(sys.argv[2])
    out.mkdir(exist_ok=False)
    for n in map(int,sys.argv[3:]):
        tic = time.perf_counter()
        z,m = seed(n,rec)
        z0 = obj(z,m,True,True)
        assert min(z0['U'].min(),z0['V'].min())>0 and z0['E']<3.
        stats = []
        def report(w):
            e,g = chart(w,m)
            stats.append([float(e),float(np.max(np.abs(g)))])
        res = minimize(chart,z,args=(m,),method='BFGS',jac=True,callback=report,
                       options=dict(maxiter=3000,gtol=3e-9))
        d = obj(res.x,m,True,True)
        assert min(d['U'].min(),d['V'].min())>0
        zz = pack(d['p'],d['x'],d['eta'],d['w'])
        rec = encode(zz,m)
        print(n,res.nit,res.message,res.fun,abs(res.jac).max(),
              min(d['U'].min(),d['V'].min()),time.perf_counter()-tic,flush=True)
        (out/f"{n}.json").write_text(json.dumps(rec,indent=2)+'\n',encoding="utf8",newline="\n")
        summary = dict(history=stats[::100]+stats[-1:],status=res.message,nit=res.nit)
        (out/f"{n}_progress.json").write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8',newline='\n')


if __name__=="__main__":
    main()
