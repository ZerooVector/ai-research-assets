"""Independent numerical checks of 三态最优.md. NumPy, no optimizers.
These checks are diagnostics. Neither the spectral identity nor the triangle
theorem uses floating-point quadrature.
"""
from pathlib import Path
import json
import math
import sys
import numpy as np


def paths(F,pi,n,cut):
    # Uniformization of the physical forward generator, including null steps.
    exit=F.sum(axis=1)/pi
    k=exit.max()*(1+1e-12)
    P=F/pi[:,None]/k+np.diag(1-exit/k)
    assert P.min()>=0 and np.max(abs(pi@P-pi))<1e-14
    state=np.zeros((len(pi),2*cut+1))
    state[:,cut]=pi
    bad=ties=mass=0.
    weight=np.exp(-k)
    for l in range(cut+1):
        bad+=weight*state[:,:cut].sum()
        ties+=weight*state[:,cut].sum()
        mass+=weight*state.sum()
        if l==cut:
            break
        update=np.zeros_like(state)
        for i,j in zip(*np.nonzero(P)):
            step=0
            if i!=j and i<n and j<n:
                step=1 if (j-i)%n==1 else -1
            update[j]+=P[i,j]*np.roll(state[i],step)
        state=update
        weight*=k/(l+1)
    assert abs(mass-1)<5e-14
    return bad+.5*ties,k,weight*k/(cut+1)/(1-k/(cut+2))


def ring(v,sigma,points):
    angle=(np.arange(points)+.5)*math.pi/points
    c=np.tanh(v/2)
    inv=c/(np.cos(angle)**2+c*c*np.sin(angle)**2)
    return .5*np.exp(-.5*sigma/v*inv).mean()


def case(t,weights,J,twigs,points=512,cut=120):
    n=len(t)
    p=np.array(weights,dtype=float)
    p=p/p.sum()
    roots=list(range(n))
    F=np.zeros((len(p),len(p)))
    for i,s in enumerate(t):
        j=(i+1)%n
        F[i,j]=J*(1/np.tanh(s)+1)/2
        F[j,i]=J*(1/np.tanh(s)-1)/2
    for j,(i,w) in enumerate(twigs,start=n):
        roots.append(roots[i])
        F[i,j]=F[j,i]=w
    assert len(roots)==len(p)
    assert abs(F.sum(axis=1)-F.sum(axis=0)).max()<2e-15
    x=F.sum()
    L=sum(t)
    sigma=2*J*L
    a=L/n
    l,r=0.,10.
    for _ in range(80):
        v=(l+r)/2
        if 2*v*np.tanh(v)<sigma/x:
            l=v
        else:
            r=v
    assert v<=a+1e-12
    physical,rate,tail=paths(F,p,n,cut)
    s=np.sqrt(p)
    grouped=np.bincount(roots,weights=p)
    U=np.eye(n)[roots]*s[:,None]/np.sqrt(grouped)
    b=np.r_[0.,np.cumsum(t[:-1])]
    dist=b[:,None]-b[None,:]
    D=np.sqrt(grouped)
    Alap=np.diag(F.sum(axis=1)/p)-np.sqrt(F*F.T)/s[:,None]/s[None,:]
    full=floor=0.
    residual=errfold=errtrace=0.
    major=np.full(n-1,np.inf)
    for th in (np.arange(points)+.5)*np.pi/points:
        A=Alap.astype(complex)
        A[-1 if not twigs else n-1,0]*=np.exp(1j*th)
        A[0,n-1]=A[n-1,0].conj()
        H=np.diag(1/np.tanh(t)+1/np.tanh(np.roll(t,1)))/2
        K=np.roll(np.diag(.5/np.sinh(t)),1,axis=1).astype(complex)
        K[-1,0]*=np.exp(1j*th)
        H=H-K-K.conj().T
        M=D[:,None]*np.linalg.inv(H)*D[None,:]
        folded=(np.exp(-abs(dist))+np.exp(dist)/(np.exp(L-1j*th)-1)
                +np.exp(-dist)/(np.exp(L+1j*th)-1))
        errfold=max(errfold,abs(H@folded-np.eye(n)).max())
        errtrace=max(errtrace,abs(M.trace()-np.sinh(L)/(np.cosh(L)-np.cos(th))))
        residual=max(residual,abs(U.T@A@U-J*np.linalg.inv(M)).max())
        l,Q=np.linalg.eigh(A)
        T=U.T@Q
        full+=np.sum(np.exp(-l)*np.diag(T.conj().T@M@T).real)
        eig=np.linalg.eigvalsh(M)[::-1]
        ref=np.sort(np.sinh(a)/n/(np.cosh(a)-np.cos((th+2*np.pi*np.arange(n))/n)))[::-1]
        major=np.minimum(major,np.cumsum(eig-ref)[:-1])
        floor+=sum(eig*np.exp(-J/eig))
    full/=2*points
    floor/=2*points
    equal=ring(a,sigma,points)
    hom=ring(v,sigma,points)
    discrepancy=abs(physical-full)
    assert max(discrepancy,errfold,errtrace,residual)<5e-12
    assert min(major[0],major[-1])>-5e-12
    assert full>=floor-5e-12 and equal>=hom-5e-12
    if not twigs:
        assert abs(full-floor)<5e-12
    if n==3 or max(t)==min(t):
        assert floor>=equal-5e-12
    def out(x):
        return format(x,".13g")
    return dict(n=n,t=t,weights=weights,J=J,twigs=twigs,x=out(x),m=out(sigma/x),
                uniformization_rate=out(rate),poisson_tail_estimate=out(tail),
                physical=out(physical),trace=out(full),projected=out(floor),
                homogeneous_same_L=out(equal),homogeneous_same_x=out(hom),
                trace_error=out(errtrace),green_error=out(errfold),
                projection_error=out(residual),path_error=out(discrepancy),
                min_partial_sums=[out(x) for x in major])


def run():
    models=[([1.,1.,1.],[1,1,1],.25,[]),
            ([1.,1.,1.],[1,2,4],.25,[]),
            ([.25,1.,1.75],[1,1,1],.25,[]),
            ([.25,1.,1.75],[1,2,4],.25,[]),
            ([.25,1.,1.75],[1,2,4,3,1],.25,[(0,.125),(3,.0625)]),
            ([.5]*5,[2,7,3,5,8,4],.125,[(1,.125)]),
            ([.25,1.,1.25,2],[1,2,3,4],.125,[]),
            ([.625,1.125,.125,1.375,1.625,2.5],[3,4,1,6,2,5],.125,[])]
    rows=[case(*a) for a in models]
    return dict(points=512,cut=120,numpy=np.__version__,cases=rows)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required.")
    path=Path(__file__).with_suffix(".json")
    data=run()
    if "--write" in sys.argv:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    saved=json.loads(path.read_bytes())
    assert len(data["cases"])==len(saved["cases"])
    assert all(data[k]==saved[k] for k in ["points","cut"])
    for u,w in zip(data["cases"],saved["cases"]):
        for k in u:
            if k in ["n","t","weights","J","twigs"]:
                assert json.loads(json.dumps(u[k]))==w[k]
            else:
                assert np.allclose(np.asarray(u[k],float),np.asarray(w[k],float),atol=5e-12,rtol=5e-12)
    print("Cycle checks",len(data["cases"]),"max path error",
          max(float(c["path_error"]) for c in data["cases"]))
