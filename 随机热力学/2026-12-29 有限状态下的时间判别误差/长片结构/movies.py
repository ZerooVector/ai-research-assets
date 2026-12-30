"""Finite-chain diagnostics for the recovery argument. Optional NumPy replay."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.linalg import eigh

ROOT = Path(__file__).resolve().parent
s=1/np.cosh(1.)
b=1-s
m=2*np.tanh(1.)
u2=(np.sinh(1.)*np.cosh(1.)-1)/(np.sinh(1.)*np.cosh(1.)+1)
kappa=s*u2/2


def price(t):
    S,C=np.sinh(1.),np.cosh(1.)
    return 1-((S+C)*np.cosh(t)-S*t*np.sinh(t))/(S*C+1)


def layouts():
    # Each group is a directed cycle or a singleton. Entries give size,
    # mass rho, and signed cycle shift zeta projected onto sqrt(c_e).
    n,idx,w=json.loads((ROOT/"witness.json").read_bytes())["trials"][3]
    chords=[]
    for i,(ix,r) in enumerate(zip(idx,w)):
        t=1-ix/n
        chords.append((i,(i+2)%5,t,float(r)*np.cosh(t)))
    yield "five",[(5,1.,0.)],chords,0.
    a=np.array([1.,1.25,0.])
    t=np.array([.86,1.05,-.98])
    a[2]=-a[:2]@np.sinh(t[:2])/np.sinh(t[2])
    yield "star",[(3,1.,0.),(1,0.,0.)],[(3,i,t[i],2*a[i]*np.cosh(t[i])) for i in range(3)],-.01
    # Two macroscopic triangles. Nonzero beta values cancel.
    yield "two",[(3,.4,.18*np.sqrt(.6)),(3,.6,-.18*np.sqrt(.4))],[
        (0,3,.84,1.6),(4,1,.84,1.6),(2,5,0.,1.)],.07
    # A second triangle with O(sqrt(x)) traffic, O(1/sqrt(x)) mass.
    yield "thin",[(3,1.,0.),(3,0.,.13)],[(0,3,.97,1.3),(4,1,.97,1.3)],.05


def K(n,diag,edges,q):
    Q=np.diag(diag).astype(complex)
    for i,j,t,L in edges:
        a=L/(2*np.cosh(t))
        Q[i,i]+=a
        Q[j,j]+=a
        Q[i,j]-=a*np.exp(1j*q*t)
        Q[j,i]-=a*np.exp(-1j*q*t)
    return Q


def value(A,p):
    w,U=eigh(A,np.diag(p),driver="gvd",check_finite=True)
    assert min(w)>-30
    return np.sum(np.exp(-w)*abs(U.conj().T@p)**2)


def build(layout,x):
    name,groups,rare,offset=layout
    n=sum(g[0] for g in groups)
    h=len(groups)
    labels=np.repeat(np.arange(h),[g[0] for g in groups])
    pool=[(labels[i],labels[j],t,L) for i,j,t,L in rare]
    rho=np.array([g[1] for g in groups])
    zeta=np.array([g[2] for g in groups])
    beta=np.sqrt(rho)*zeta
    assert abs(beta.sum())<1e-14
    delta=np.array([0.,offset])[:h]
    delta[0]=-delta.sum()-kappa*zeta@zeta-sum(L*price(t)/np.cosh(t) for _,_,t,L in rare)
    D=sum(L for _,_,t,L in rare)
    heat=sum(2*t*L*np.tanh(t) for _,_,t,L in rare)
    def imbalance(edges):
        r=np.zeros(n)
        for i,j,t,L in edges:
            r[i]+=L*np.tanh(t)
            r[j]-=L*np.tanh(t)
        return r
    flow=imbalance(rare)
    hot=[]
    for k,(r,p,a) in enumerate(groups):
        ids=np.where(labels==k)[0]
        assert abs(sum(flow[ids]))<1e-12
        if r==1:
            continue
        M=x*p if p else np.sqrt(x)
        adjust=-np.cumsum(flow[ids])
        for l,i in enumerate(ids):
            hot.append((i,ids[(l+1)%r],M/r*np.tanh(1.),adjust[l],1+a/np.sqrt(M)))
    J0,dk,t0=np.array(hot).T[2:]
    def solve(shift):
        t=t0+shift
        a=(x-D-np.sum(dk/np.tanh(t)))/np.sum(J0/np.tanh(t))
        J=J0*a+dk
        return (2*t@J+heat-x*m)/x,J/np.tanh(t),t
    r=brentq(lambda r:solve(r)[0],-1/np.sqrt(x),1/np.sqrt(x),xtol=1e-15)
    err,L,t=solve(r)
    assert abs(err)<1e-12
    edges=rare+[(i,j,d,u) for (i,j,*_),d,u in zip(hot,t,L)]
    assert min(L)>0 and min(t)>0 and len({tuple(sorted((i,j))) for i,j,_,_ in edges})==len(edges)
    activity=abs(sum(L for _,_,_,L in edges)/x-1)
    entropy=abs(sum(L*2*t*np.tanh(t) for _,_,t,L in edges)/x-m)
    balance=max(abs(imbalance(edges)))/x
    target=np.zeros(n)
    for i,j,t,L in edges:
        c=L*(1-1/np.cosh(t))/2
        target[i]+=c
        target[j]+=c
    gamma=np.array([delta[i]/groups[i][0] for i in labels])
    gamma[0]+=target.sum()-b*x-gamma.sum()
    pi=(target-gamma)/(b*x)
    assert min(pi)>0 and max(activity,entropy,balance,abs(pi.sum()-1))<1e-12
    def limiting(j,y):
        q=j*2*np.pi
        A=K(h,delta+s/2*(q*q*zeta**2+2*q*y*beta+y*y*rho),pool,q)
        if min(rho)==0:
            assert h==2 and A[1,1].real>0
            A=A[:1,:1]-A[:1,1:]@A[1:,:1]/A[1,1]
        return value(A,rho[rho>0])
    def current(q):
        return value(K(n,gamma,edges,q),pi)
    points=[]
    for j in range(3):
        for y in [-.7,0.,.7]:
            ref=limiting(j,y)
            meas=current(2*np.pi*j+y/np.sqrt(x))
            points.append([j,y,float(ref),float(meas),float(abs(meas-ref))])
    frac=current(2*np.pi/groups[0][0])
    return {"layout":name,"x":x,"edges":[[int(i),int(j),float(t),float(L)] for i,j,t,L in edges],
           "masses":pi.tolist(),"errors":[float(z) for z in [activity,entropy,balance,abs(pi.sum()-1)]],
           "peaks":points,"peak_error":max(r[-1] for r in points),"fractional":float(frac)}


def run():
    results=[]
    for layout in layouts():
        for x in [10**5,10**6,10**7,10**8]:
            row=build(layout,x)
            print(row["layout"],x,row["peak_error"],row["fractional"],flush=True)
            results.append(row)
    return results


if __name__=="__main__":
    rows=run()
    dest=ROOT/"movies.json"
    if sys.argv[1:]==["--write"]:
        dest.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    else:
        for a,d in zip(rows,json.loads(dest.read_bytes()),strict=True):
            for k in ["layout","x"]:
                assert a[k]==d[k]
            for k in ["edges","masses","errors","peaks","fractional","peak_error"]:
                np.testing.assert_allclose(a[k],d[k],atol=1.e-6,rtol=1.e-11)
        print("Finite-chain diagnostics matched.")
