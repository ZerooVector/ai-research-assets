"""Dual bootstrap discovery. Grid constraints are diagnostics only."""
import numpy as np
import cvxpy as cp
import json
import sys
from pathlib import Path

def search(n=80, lam=0, q=1/20, h=2, rounds=8, scale=1.0, save=True, safe=False, spectral=False, legacy=False):
    a=(1-q)/(1+q)
    v=1-a*a
    z=(h-np.sqrt(h*h-4*a*a))/2
    b=1+a*a/(1+h+lam)
    hi=1+b/lam if lam>0 else float("inf")
    # Work in coordinate x, where normalized resolvent is 1 + a*x/(1+h+l).
    # Drift of x = (t-1)*d + (l+t)*x - a, d=(1+h+l)/a
    d=(1+h+lam)/a
    xlo=-d
    xhi=d*(hi-1)
    x=np.sort(np.unique(np.r_[np.linspace(max(xlo,-2)*scale,min(xhi,1.5)*scale,n+1),
                     xlo, np.linspace(xlo,-2*scale,n//4), np.linspace(1.5*scale,min(6,xhi),n//4),
                     min(10,xhi),min(30,xhi), min(300,xhi)]))
    x=x[(x>=xlo)&(x<=xhi)]
    if safe:
        assert -1-z<lam
        # More knots near the left edge and around the two main atoms.
        # Beyond the final knot A=-w, B'=-w and U,V are constant.
        if lam<=0:
            x=xlo+0.05*np.expm1(np.linspace(0,np.log1p((80-xlo)/.05),n+1))
        elif legacy:
            # Reproduce the failed endpoint-only discovery runs for lam>0.
            x=np.linspace(xlo,xhi,n+1)
        else:
            x=xhi-0.6*np.expm1(np.linspace(np.log1p((xhi-xlo)/.6),0,n+1))
    # A' >= (A - B')^2/4. Represent A continuous p.w. affine,
    # B continuous quadratic with B'=A-2p on each cell.
    N=len(x)
    A=cp.Variable(N)
    B=cp.Variable(N)
    p=cp.Variable(N-1)
    u,w,c,m,k,D=[cp.Variable() for _ in range(6)]
    # r coefficient B+u+w*x, t coefficient A*(x+d)-B+c, constant K
    # K=A*(l*x-d-a)+m*x+k
    # J+U*r+V*t+K+D*rt>=0. Enforce K>=0 and D>=0, then
    # U*exp(z)+V*exp(-z)+4*z*sinh(z)+2*sqrt(D*K)>=0, z=log(r/t)/2
    dx=np.diff(x)
    constraints=[B[1:]-B[:-1]==cp.multiply(dx,(A[:-1]+A[1:])/2-2*p),
                 cp.multiply(dx,cp.square(p))<=A[1:]-A[:-1],D>=0,B[0]==0]
    K=cp.multiply(lam*x-d-a,A)+m*x+k
    U=B+u+w*x
    V=cp.multiply(x+d,A)-B+c
    if spectral:
        assert safe
        H=cp.Variable(N,nonneg=True)
        cost1,cost2=cp.Variable(N-1),cp.Variable(N-1)
        dH=cp.multiply(1/dx,H[1:]-H[:-1])
        constraints+=[H<=4,A[1:]-A[:-1]>=cp.multiply(dx,cost1+cost2)]
        for h0 in (H[1:],H[:-1]):
            constraints.extend([cp.SOC(cost1+h0,cp.vstack([dH,cost1-h0]),axis=0),
                                cp.SOC(cost2+1-h0/4,cp.vstack([2*p,cost2-1+h0/4]),axis=0)])
        K=K+(1+z)*H
        U=U-H/2
        V=V-H/2
    if safe:
        if lam<=0:
            constraints.extend([A[-1]==-w,m-lam*w>=0])
        margin=cp.Variable(N,nonneg=True)
        defect=cp.multiply(dx,A[1:]-A[:-1])/8
        constraints.extend([margin[1:]>=defect,margin[:-1]>=defect])
        if not legacy:
            K=K-2*max(0.,lam)*margin
        U=U-margin
        V=V-margin
    R=cp.Variable(N)
    constraints += [K>=0,cp.SOC(D+K,cp.vstack([2*R,D-K]),axis=0)]
    val=-(k+u+w*a+c+D*v)
    for j in range(rounds):
        if j==0:
            zz=np.linspace(-4.,4.,33)
            constraint0=cp.reshape(U,(N,1),order="C")@np.exp(zz[None,:])+cp.reshape(V,(N,1),order="C")@np.exp(-zz[None,:])+4*zz*np.sinh(zz)+2*cp.reshape(R,(N,1),order="C")>=0
            constraints.append(constraint0)
        else:
            s=np.linspace(-6,6,12001)
            G=U.value[:,None]*np.exp(s)+V.value[:,None]*np.exp(-s)+4*s*np.sinh(s)
            for i in range(2):
                z0=s[np.argmin(G[:,6000*i:6000*i+6001],axis=1)+6000*i]
                for step in range(4):
                    e,f=np.exp(z0),np.exp(-z0)
                    gp=U.value*e-V.value*f+4*np.sinh(z0)+4*z0*np.cosh(z0)
                    gpp=U.value*e+V.value*f+8*np.cosh(z0)+4*z0*np.sinh(z0)
                    z0=np.clip(z0-np.clip(gp/np.maximum(gpp,0.01),-.001,.001),-6.,6.)
                constraints.append(cp.multiply(U,np.exp(z0))+cp.multiply(V,np.exp(-z0))+4*z0*np.sinh(z0)+2*R>=0)
        prob=cp.Problem(cp.Maximize(val),constraints)
        prob.solve(solver="CLARABEL",max_iter=200,tol_gap_abs=1e-9,tol_gap_rel=1e-10,tol_feas=1e-10)
        if prob.value is None or not np.isfinite(prob.value):
            raise ArithmeticError(prob.status)
        print(lam,n,j,prob.status,prob.value,prob.value*(1+q)/3, flush=True)
    values=dict(zip("uwcmkD",map(lambda t:float(t.value),[u,w,c,m,k,D])))
    print(values)
    data=dict(q=q,h=h,lam=lam,n=n,rounds=rounds,x=x.tolist(),A=A.value.tolist(),B=B.value.tolist(),p=p.value.tolist(),
              values=values,estimate=prob.value)
    if save:
        tag="candidate" if safe else "grid"
        if spectral:
            tag="corrected" if lam>0 and not legacy else "spectral"
            data["H"]=H.value.tolist()
        Path(f"{tag}_{n}_{lam}.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    return data

if __name__=="__main__":
    search(int(sys.argv[1]),float(sys.argv[2]),safe="--safe" in sys.argv,spectral="--spectral" in sys.argv,
           legacy="--legacy" in sys.argv)
