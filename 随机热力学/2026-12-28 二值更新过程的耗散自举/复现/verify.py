"""Solver-free rational replay for the binary renewal lower bound. Python >=3.10."""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt
from pathlib import Path
import json
import sys
import csv

if not __debug__:
    raise RuntimeError("Rerun without -O. This verifier requires assertions.")

ROOT = Path(__file__).resolve().parent
S = 10**14
floor = lambda x: F(x*S//1, S)
def sqrt_down(x):
    assert x>=0
    return F(isqrt(int(x*S*S)), S)

def log_small(t):
    """Lower bound for -ln(t) on [1/2,1]."""
    assert F(1,2)<=t<=1
    v = (1-t)/(1+t)
    y = 0
    for j in reversed(range(19)):
        y = F(2,2*j+1)+v*v*y
    return floor(v*y)

LOG2=log_small(F(1,2))

@lru_cache(None)
def neglog(t):
    assert 0<t<=1
    i=0
    while t<F(1,2):
        t*=2
        i+=1
    return i*LOG2+log_small(t)

def cone(U,V,R):
    """Prove U + V*y^2 + 2 R*y -2(1-y^2)*log(y)>=0 for every y in (0,1].
    The tangent to -log at a dyadic midpoint gives a cubic minorant.
    The four Bernstein coefficients on the interval are checked exactly.
    """
    queue=[(F(0),F(1),0)]
    count=depth=0
    while queue:
        l,r,n=queue.pop()
        c=(l+r)/2
        a=2*(1+neglog(c))
        b=2/c
        g,h,i,j=U+a,2*R-b,V-a,b
        L=g+l*(h+l*(i+l*j))
        H=g+r*(h+r*(i+r*j))
        L1=3*L+(r-l)*(h+l*(2*i+3*j*l))
        H1=3*H-(r-l)*(h+r*(2*i+3*j*r))
        depth=max(depth,n)
        if min(L,H,L1,H1)>=0:
            count+=1
            continue
        if n>=32:
            raise ValueError(("cone failure",float(l),float(L),float(H),float(U),float(V),float(R)))
        queue.extend([(l,c,n+1),(c,r,n+1)])
    return count,depth

def rounded(y):
    return F(round(S*y),S)

def verify(source, eps):
    raw=json.loads((ROOT/source).read_text(encoding="utf-8"),parse_float=F)
    assert raw["q"]==F(1,20) and raw["h"]==2
    q=F(1,20)
    a=(1-q)/(1+q)
    lam=raw["lam"]
    assert 0<q<1 and -2<lam and (2+lam)**2>1-a*a
    d=(3+lam)/a
    u,w,c,m,k,D=[rounded(raw["values"][v]) for v in "uwcmkD"]
    assert D>0
    x=[-d]+[rounded(v) for v in raw["x"][1:]]
    A=[rounded(v) for v in raw["A"]]
    p=[rounded(v) for v in raw["p"]]
    H=[rounded(v) for v in raw.get("H",[0]*len(A))]
    assert len(H)==len(A) and min(H)>=0 and max(H)<4
    omega=2-sqrt_down(1-a*a)-F(1,S)
    assert (2-omega)**2>=1-a*a and omega<2
    # Reconstruct a continuous spline over the rational knots.
    if lam<=0:
        A[-1]=-w
        assert m+lam*A[-1]>=0
    else:
        x[-1]=(d+a)/lam
    assert len(A)==len(x)==len(p)+1
    B=[F(0)]
    loss=[F(0)]*len(x)
    clips=0
    for i,trial in enumerate(p):
        dx=x[i+1]-x[i]
        da=A[i+1]-A[i]
        assert dx>0 and da>=0
        h0,h1=sorted(H[i:i+2])
        assert h0>0 or h1==0
        e=(h1-h0)**2/(4*dx**2*h0) if h0 else F(0)
        low=sqrt_down((da/dx-e)*(1-h1/4))
        phi=max(-low,min(low,trial))
        clips+=int(phi!=trial)
        assert da>=dx*(phi*phi/(1-h1/4)+e)
        B.append(B[-1]+dx*((A[i]+A[i+1])/2-2*phi))
        loss[i]=max(loss[i],da*dx/8)
        loss[i+1]=max(loss[i+1],da*dx/8)
    u+=eps
    c+=eps
    k+=eps
    costs=depth=0
    for i,z in enumerate(x):
        K=A[i]*(lam*z-d-a)+m*z+k+omega*H[i]-2*max(0,lam)*loss[i]
        U=B[i]+u+w*z-loss[i]-H[i]/2
        V=A[i]*(z+d)-B[i]+c-loss[i]-H[i]/2
        if K<0:
            raise ValueError(("K",i,float(K)))
        R=sqrt_down(D*K)
        for X,Y in [(U,V),(V,U)]:
            try:
                b,r=cone(floor(X),floor(Y),R)
            except ValueError as exc:
                raise ValueError(("index",i,float(z),exc.args))
            costs+=b
            depth=max(depth,r)
    value=-(u+w*a+c+k+D*(1-a*a))*(1+q)/3
    return dict(input=source,q=str(q),discount=str(lam),epsilon=str(eps),
                intervals=len(p),clips=clips,bernstein_boxes=costs,max_depth=depth,
                lower_num=value.numerator,lower_den=value.denominator,
                lower_floor_12=int(value*10**12))

if __name__=="__main__":
    if len(sys.argv)>1:
        print(verify(sys.argv[1],F(sys.argv[2])))
    else:
        rows=[verify(s,F(e)) for s,e in json.loads((ROOT/"levels.json").read_text()).items()]
        for row in rows:
            print(row)
        with (ROOT/"certified.csv").open("w",encoding="utf-8",newline="") as stream:
            out=csv.DictWriter(stream,list(rows[0]),lineterminator="\n")
            out.writeheader()
            out.writerows(rows)
