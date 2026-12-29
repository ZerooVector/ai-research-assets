"""Second enclosure for the half-step inequalities. CPython standard library.
Independent of arith.py, universal.py and their JSON files. Run without -O.
Uses rational arithmetic, exact series for exponentials at 1/400,
a geometric progression for r, and midpoint quadrature for integral j.
"""
from fractions import Fraction as F
import json
from pathlib import Path
import sys


if not __debug__:
    raise RuntimeError("Assertions required.")
S=10**13
M=96
N=200
u=F(1,2*N)
# Alternating exp(-1/400) series.
p=F(1)
e=p
for k in range(1,10):
    p*=-u/k
    e+=p
down=(e*S)//1
up=-((-(e-p)*S)//1)
assert 0<down<up<S


def ceildiv(a,b):
    return -(-a//b)


def log_int(x,upper):
    # log(1+x) = integral_0^1 x/(1+t*x) dt.
    # Composite midpoints underestimate.  The error on cell k is
    # at most x^3 / (12*(M+k*x)^3) by the second derivative bound.
    assert x>0
    n,d=x.numerator,x.denominator
    tot=sum((2*n*S)//(2*M*d+(2*k+1)*n) for k in range(M))
    if upper:
        # sum_{k>=0} (M+k*x)^-3 <= M^-3 + 1/(2*x*M^2).
        tot+=M+ceildiv(S*(2*n**3+M*n*n*d),24*M**3*d**3)
    return F(tot,S)


def j(x,upper):
    a=(1+1/x)*log_int(x,upper)-1
    return F(ceildiv(a.numerator*S,a.denominator) if upper else (a*S)//1,S)


def U(x,upper):
    # Roots of y^2-2y+1/2. Compare directly to rational endpoints.
    small=F(292893,10**6)
    large=F(1707106,10**6)
    dz=F(1,10**6)
    poly=lambda y:y*y-2*y+F(1,2)
    assert poly(small)>0>poly(small+dz) and poly(large)<0<poly(large+dz)
    b=0 if upper else dz
    return (j(x/(small+b),upper)+j(x/(large+b),upper))/2


def check():
    # Use w=exp(-v/2) as the independent exponential. Enclose both
    # residuals before rescaling by (1-r)^2/v, using the unsimplified sum.
    L=H=S
    records=[]
    for i in range(6*N):
        p,q=L,H
        L,H=L*down//S,ceildiv(H*up,S)
        if i<3*N//2:
            continue
        a,b=F(i,N),F(i+1,N)
        m,n=F(L,S),F(q,S)
        r,t=m*m,n*n
        assert 0<r<t<1
        f=min(a*a/14,(1+t)**2/(1+4*t+t*t))
        g=min(b*b/14,(1+r)**2/(1+4*r+r*r))
        c=2*g*n/(1+t)
        assert 0<f<=g<1 and c<1
        h=a/2
        T=b*(1+t)/(1-t)
        G=1+2*t/(1-t)+2*t*b/(1-t)**2
        R=(1+c/(3-3*c))*(g/(1+r))**2*G
        V=b/(1-t)**2
        s=U(T,True)-1
        if s<0:
            K=a*s/(1-r)**2
        else:
            K=V*s
        x=(2*f*h*j(h,False)/(1+t)-R)/V
        y=(2*f*h*U(h,False)/(1+t)-K-R)/V
        assert min(x,y)>F(1,400),(i,float(x),float(y))
        records.append((i,(10**9*x)//1,(10**9*y)//1))
    assert len(records)==9*N//2
    assert U(F(12,5),True)<1-F(1,400)
    assert j(F(3),False)>F(4,5)
    assert H*20<S and log_int(F(1),True)<F(7,10)
    low=[]
    for k in [1,2]:
        v=min(records,key=lambda row:row[k])
        low.append({"margin_nano":v[k],"left":str(F(v[0],N))})
    return {"step":"1/"+str(N),"count":len(records),
            "midpoints_per_log":M,"margin_lowers":low}


if __name__=="__main__":
    result=check()
    path=Path(__file__).with_suffix(".json")
    if "--write" in sys.argv:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    assert json.loads(path.read_bytes())==result
    print("Independent inequalities OK",result)
