"""Optional search for lower and upper trial data. Prints to stdout only."""
import numpy as np,sys
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"临界六阶"))
import insert as t,large,trial
from scipy.linalg import eigh_tridiagonal
from ceiling import TESTS
def cols(x,d,n,k):
    # n is new half
    m=len(x)
    dx=np.diff(np.r_[-1,x])
    if k==0:
        orig=np.log(np.arange(1,m+1))
        y=np.log(np.arange(1,n+1)*m/n)
        a=np.exp(PchipInterpolator(orig,np.log(dx))(y))*(m/n)
        b=np.exp(PchipInterpolator(orig,np.log(d))(y))*(m/n)
    else:
        orig=np.log(np.arange(1,m+1))
        y=np.log(np.arange(1,n+1)*m/n)
        def f(z):
            tmp=PchipInterpolator(orig,np.log(z))
            return np.exp(np.where(y<=0,np.log(z[0])+tmp(0,1)*y,tmp(y)))
        a=f(1+x)
        b=f(d)*(m/n)
        return a-1,b
    return np.cumsum(a)*((1+x[-1])/sum(a))-1,b
def compute(x,d,k,n,code='auto',iterations=1200):
    m=len(x)//2
    u,a=cols(x[:m],d[:m],n,k)
    w,b=cols(-x[::-1][:m],d[::-1][:m],n,k)
    x=np.r_[u,-w[::-1]]
    d=np.r_[a,b[::-1]]
    start=t.pack(x,d)
    ft=None if code=='auto' else (-1.)**np.arange(2*n)
    res=minimize(t.obj,start,args=(ft,0),method="L-BFGS-B",jac=True,bounds=[(-11,11)]*(2*n)+[(-11,12)]*(2*n),options=dict(maxiter=iterations,ftol=3e-16,gtol=1.e-12,maxcor=50,maxls=40))
    f=-t.obj(res.x)[0]
    x,d=t.points(res.x)[:2]
    print(n,k,code,res.nit,-t.obj(start)[0],f,np.linalg.norm(res.jac),x[0],x[-1],max(d),res.message,flush=True)
    return f,x,d
def build(x,d):
    xx=np.array(x,float)
    dd=np.array(d,float)
    c=1.5/np.diff(np.r_[-1,xx,1])
    h=(c[1:]+c[:-1])/dd;f=-c[1:-1]/np.sqrt(dd[1:]*dd[:-1])
    w=eigh_tridiagonal(h,f,eigvals_only=True)
    return dict(locations=x,mass=d,shifts=[f"{u:.10f}" for u in w])

def lower():
    x,d=np.array(large.Y,float),np.array(large.D0,float)
    samples=[build(large.Y,large.D0)]
    for n in [24,36,54,81,122,183]:
        f,x,d=max([compute(x,d,k,n,c) for c in ('auto','alternate') for k in [0,1]],
                  key=lambda x:x[0])
        samples.append(build([f"{u:.14f}" for u in x],[f"{u:.14f}" for u in d]))
    print(json.dumps(samples,indent=1))


def upper():
    _,r,e,C,p=TESTS[-1]
    v=np.array([r,e]+p,float)
    for rank in [16,24,34]:
        F,J=trial.upper(rank,n=240)
        ini=np.r_[v,np.zeros(rank+2-len(v))]
        result=minimize(F,ini,method="BFGS",jac=J,options=dict(gtol=1e-13,maxiter=400))
        v=result.x
        print(rank,result.fun,np.linalg.norm(result.jac))
        np.set_printoptions(linewidth=250,precision=16)
        F(v,True)
        print([f"{t:.16f}" for t in v],flush=True)


if __name__=="__main__":
    if sys.argv[1:]==["upper"]:
        upper()
    elif sys.argv[1:]==["lower"]:
        lower()
    else:
        raise RuntimeError("Choose upper or lower.")
