"""Rational enclosure for the half-step proof in 全片长界.md.
No special functions, quadrature packages, random samples or floating point.
"""
from fractions import Fraction as F
from functools import cache
from math import isqrt
from arith import exp_range, S, shown, emit, ceil


B = 10**14
DELTA = F(1,400)
TWO = F(2)


def lo(x):
    return F((x*B)//1,B)


def hi(x):
    return F(ceil(x*B),B)


def unit_log(t):
    # log(t)=2 atanh(w). For 1<=t<=2, w<=1/3.
    assert 1<=t<=2
    w=(t-1)/(t+1)
    a=w
    s=0
    for k in range(14):
        s+=a/(2*k+1)
        a*=w*w
    return lo(2*s),hi(2*(s+a/(29*(1-w*w))))


LOG2 = unit_log(TWO)


def j(x,upper):
    # j(x) = integral_0^1 log(1+tx) dt.
    assert isinstance(x,F) and x>0
    y=x+1
    k=0
    while y>2:
        y/=2
        k+=1
    lg=unit_log(y)[upper]+k*LOG2[upper]
    return (hi if upper else lo)((1+1/x)*lg-1)


ROOT_LO=F(isqrt(2*B*B),B)
ROOT_HI=ROOT_LO+F(1,B)
assert ROOT_LO**2<=2<ROOT_HI**2


def U(x,upper):
    # Both j arguments rounded in the required direction.
    side=hi if upper else lo
    e,f=(ROOT_HI,ROOT_LO) if upper else (ROOT_LO,ROOT_HI)
    return (j(side(x*(2+e)),upper)+j(side(x*(2-f)),upper))/2


@cache
def endpoint(v):
    # Bounds in the order r-, r+, f-, f+, a-, T+, sech(a)+.
    r0,r1=exp_range(-v)
    r0,r1=lo(F(r0,S)),hi(F(r1,S))
    a=v/2
    assert F(3,2)<=v<=6 and v*v/14>=0 and 0<r0<=r1<1
    f=lambda r:min(v*v/14,1/(1+2*r/(1+r)**2))
    se=hi(2*F(exp_range(-a)[1],S)/(1+r0))
    return r0,r1,lo(f(r1)),hi(f(r0)),a,hi(v*(1+r1)/(1-r1)),se


def cell(left,right):
    # a,T,f grow with v, r and sech(a) decrease. Use rectangular bounds.
    _,r1,f0,_,a,_,se=endpoint(left)
    r0,_,_,f1,_,T,_=endpoint(right)
    c=f1*se
    assert 0<c<1
    d=f0*(1-r1)**2/(1+r1)
    C=(1+c/(3*(1-c)))*f1*f1*(1-r0*r0+2*right*r1)/((1+r0)**2*left)
    return lo(d*j(a,False)-C),lo(1+d*U(a,False)-U(T,True)-C)


def run(N):
    # Auxiliary tail inequalities for v<=3/2 and v>=6.
    assert LOG2[1]<F(7,10)
    assert exp_range(F(-6))[1]*400<S
    assert exp_range(F(-3))[1]*20<S
    assert endpoint(F(3,2))[5]<F(12,5)
    small=1-U(F(12,5),True)
    assert small>DELTA and j(F(3),False)>F(4,5)
    assert F(28,27)*F(103,100)/6<F(18,100)
    assert 1-F(7,10)-F(3,400)-F(15,400)-F(18,100)>DELTA
    report={"denominator":N,"delta":str(DELTA),
            "small_margin_lower":shown(small,small,9)[0],"groups":[]}
    for k in range(3,12):
        rows=[]
        for i in range(k*N//2,(k+1)*N//2):
            a,b=F(i,N),F(i+1,N)
            A,D=cell(a,b)
            assert min(A,D)>DELTA,(a,b,A,D)
            rows.append((a,A,D))
        report["groups"].append({
            "v":[str(F(k,2)),str(F(k+1,2))],"count":len(rows),
            "lower_bounds":[shown(m,m,9)[0] for m in [min(r[i] for r in rows) for i in [1,2]]],
            "worst_left_endpoints":[str(min(rows,key=lambda r:r[i])[0]) for i in [1,2]]})
    return report


if __name__=="__main__":
    emit("universal.json",run(128))
