"""Extend verified seed with L-BFGS using alternating mode assignments."""
import json,sys
from pathlib import Path
import time
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'固定驱动'
sys.path.insert(0,str(OLD))
from enlarge import seed,chart,pack,encode
from path_search import obj
import pivot_input,path_search
path_search.eigh_tridiagonal=lambda d,e,lapack_driver:eigh_tridiagonal(d,e,lapack_driver="stevd")

def improve(n,rec,nit=650,method='L-BFGS-B'):
    path_search.logfloor=1e-18
    z,m=seed(n,rec)
    start=time.perf_counter()
    q=obj(z,m,True,True)
    def acceptable(q):
        return np.isfinite(q["E"]) and min(min(q[v]) for v in ("U","V","b","c"))>0 and q["E"]<3.
    assert acceptable(q)
    hist=[]
    count=0
    def cost(v):
        nonlocal count
        f,g=chart(v,m)
        if count%50==0:
            hist.append([count,float(f),float(np.linalg.norm(g,ord=np.inf))])
            print(n,*hist[-1],round(time.perf_counter()-start,1),flush=True)
        count+=1
        return f,g
    pars=dict(maxiter=nit,gtol=1e-10)
    if method=='L-BFGS-B':
        pars.update(ftol=5.e-16,maxcor=45,maxls=50)
    res=minimize(cost,z,jac=True,method=method,options=pars)
    q=obj(res.x,m,True,True)
    hist.append([count,float(res.fun),float(abs(res.jac).max())])
    if not acceptable(q):
        print(n,'REJECT',q['E'],[q[k].min() for k in ("U","V","b","c")])
        raise ArithmeticError("bad chain")
    print(n,res.message,res.nit,res.fun,abs(res.jac).max(),time.perf_counter()-start,flush=True)
    out=pivot_input.encode(encode(pack(q['p'],q['x'],q['eta'],q['w']),m))
    return dict(proposal=out,progress=dict(method=method,limit=nit,status=str(res.message),history=hist,nit=res.nit))

def read(name):
    return json.loads(Path(name).read_bytes())
if __name__=="__main__":
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
    if sys.argv[2]=="default":
        rec=read(OLD/"extension_seeds.json")[-1]["proposal"]
    else:
        rec=read(sys.argv[2])["proposal"]
    for order in sys.argv[3:]:
        args=order.split("/")
        n=int(args[0])
        q=improve(n,rec,int(args[1]) if len(args)>1 else 650,args[2] if len(args)>2 else 'L-BFGS-B')
        with (out/f"{n}.json").open('x',encoding='utf8',newline='\n') as f:
            json.dump(q,f,indent=1)
            f.write('\n')
        rec=q["proposal"]
