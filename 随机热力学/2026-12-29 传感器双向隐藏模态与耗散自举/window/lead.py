"""Order asymptote with one tilted counting integral. Rational enclosures."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import json
import sys
from critical_orders import I, atanh, params, bifurcation, pos, view

here=Path(__file__).resolve().parent


def exp_minus(x):
    """Alternating even and odd partial sums. At most four in the argument."""
    def bounds(t):
        a=F(t,I.unit)
        assert 0<=a<=4
        s=term=F(1)
        for j in range(1,45):
            term*=-a/j
            s+=term
        return I(s-term*a/45,s)
    return I.make(bounds(x.hi).lo,bounds(x.lo).hi)


def maximum(C,theta):
    def values(t):
        e=exp_minus(t)
        y=1-e
        z=y/t
        b=theta*C/(C+z)
        deriv=1-theta**2*C*(C+z**2/e)/(C+z)**2
        return deriv,y*(1-theta*b)/2,b
    if (C*(theta**2-1)-1).lo>=0:
        return I(0),I(0),None
    pos(1-C*(theta**2-1))
    lo,hi=I.unit//10000,4*I.unit
    def rad(j):
        return values(I.make(j,j))[0]
    pos(rad(lo),-rad(hi))
    while hi-lo>2*10**6:
        m=(lo+hi)//2
        h=rad(m)
        if h.lo>0:
            lo=m
        elif h.hi<0:
            hi=m
        else:
            off=1
            while rad(m-off).lo<=0 or rad(m+off).hi>=0:
                off*=2
            lo=max(lo,m-off)
            hi=min(hi,m+off)
            break
    pos(rad(lo),-rad(hi))
    x=I.make(lo,hi)
    diff,M,b=values(x)
    pos(b,1-b,M,1-2*M)
    assert diff.lo<=0<=diff.hi
    return x,M,b


def data(d):
    g=bifurcation(d)
    z,r,W,h,X,m=params(d,g)
    u=2*(g+z)/(W*(1+m))
    K=g*g+z+2*g*z
    Z=K+2*g*r*(1+u)-z*r*u*u
    a=K+z*r*u*(u+2)
    b=K-2*r*g/u+r/u**2
    q=a/Z
    n=(W-2*z*u*h-z*r*u**2)/(W*Z)
    P=(g+q)/W
    J=h*P-1+n*r
    D=1+r*(X-P-n)
    theta=1/(d*u*u)
    C=(2-D)/D
    A=z*J*J/D
    om=b/(a+b)
    Pg=(1-2*g*P)/W
    Dg=r*(-1/W-Pg)
    Jg=P+h*Pg
    Yg=z*Jg+r*(P+g*Pg+n)
    L=-2*n*(g+z)-2*z*u*Jg+z*u*u*Dg
    R=2*n*(g+z)-2*Yg/u-Dg/u**2
    H=om*L+(1-om)*R
    pos(D,2-D,theta-1,2*u-1,n,J,A,H)
    alt=2*(u+1)**2*(h*u*u+u+1)/((g*u*u+1)*(g*u**3+2*u**3+3*u*u+3*u+1))
    assert (D-alt).lo<=0<=(D-alt).hi
    return g,u,C,theta,om,H,A,L,R,a,b


def tab(val):
    d=I(F(val))
    g,u,C,theta,om,H,A,L,R,a,b=data(d)
    x,M,bias=maximum(C,theta)
    scale=(1-om+om*M)
    n1=(L-H*M/scale)/a
    assert (R+b*n1-H/scale).lo<=0<=(R+b*n1-H/scale).hi
    coef=A*scale/H
    h=g+1
    S=h*u**2+u+1
    V=(g+2)*u**3+3*u**2+3*u+1
    N=g*u**2*(u+1)**2+(g*u-1)*S
    T=g**2*u**3+2*g*(u**3+u**2+u)-u**2-u-1
    alt=g*u*u*h*(u+1)*(g*u*u*(u+1)**2+(g*u-1)*S*M)/(2*V*T)
    assert (coef-alt).lo<=0<=(coef-alt).hi and ((g*u-1)*S/N-om).lo<=0<=((g*u-1)*S/N-om).hi
    coef=I.make(max(coef.lo,alt.lo),min(coef.hi,alt.hi))
    assert coef.hi-coef.lo<10**10
    return dict(d=val, G=view(g,15), u=view(u,14), C=view(C,14), theta=view(theta,13),
                omega=view(om,14), A=view(A,14), H=view(H,14),
                x=view(x,13), M=view(M,14), bias=None if bias is None else view(bias,14),
                old_lower=view((1-om)*A/H,13), old_upper=view(A/H,13),
                leading=view(coef,13), limiting_slope=view(n1,13))


def test(d):
    _,_,C,t,*_=data(d)
    return C/(1+C)-1/t**2


def crossing():
    lo,hi=91*I.unit//100,94*I.unit//100
    def evaluate(y):
        return test(I.make(y,y))
    while hi-lo>10**5:
        m=(lo+hi)//2
        v=evaluate(m)
        if v.lo>0:
            lo=m
        elif v.hi<0:
            hi=m
        else:
            off=1
            while evaluate(m-off).lo<=0 or evaluate(m+off).hi>=0:
                off*=2
            lo=max(lo,m-off)
            hi=min(hi,m+off)
            break
    pos(evaluate(lo),-evaluate(hi))
    box=I.make(lo,hi)
    edges=view(box,16)
    left,right=[test(I(F(val))) for val in edges]
    pos(left,-right)
    return dict(d=edges,test_left=view(left,20),test_right=view(right,20))


@lru_cache(maxsize=8192)
def xpart(k):
    if k==0:
        return I(1)
    if k==I.unit:
        return I(0)
    d=I.make(k,k)
    return (1-d**2)*atanh(d)/d


@lru_cache(maxsize=16384)
def ypart(k,j):
    d=I.make(k,k)
    g=I.make(j,j)
    if k==0:
        return I(0)
    return g/(g**2-d**2)-atanh(d/g)/d


def classify(d,g,region):
    z=d**2
    W=g**2-z
    r=1-z
    h=1+g
    # m = X(d) - (1-d^2)Y(d,g) with X decreasing, Y increasing in d and decreasing in g.
    m=I.make(xpart(d.hi).lo,xpart(d.lo).hi)-r*I.make(
        ypart(d.lo,g.hi).lo,ypart(d.hi,g.lo).hi)
    F0=m**2+4*z*h*(g+z)/W**2-1
    if F0.lo>0 or F0.hi<0:
        return "no_root",None
    if m.lo<0:
        m=I.make(0,m.hi)
    u=2*(g+z)/(W*(1+m))
    S=h*u*u+u+1
    B=g*u*u+1
    V=(g+2)*u**3+3*u*u+3*u+1
    halfD=(u+1)**2*S/(B*V)
    diff=1-halfD-z*u**4
    if region==0:
        return ("positive",diff) if diff.lo>0 else (None,None)
    if region==2:
        return ("negative",-diff) if diff.hi<0 else (None,None)
    md=-2*d*m/r+(1-m)/d-2*d*g*r/W**2
    mg=2*z*r/W**2
    G=4*z*h*(g+z)/W**2
    Fd=2*m*md+G*(2/d+2*d/(g+z)+4*d/W)
    Fg=2*m*mg+G*(1/h+1/(g+z)-4*g/W)
    if Fg.hi>=0:
        return None,None
    gp=Fd/(-Fg)
    up=u*((gp+2*d)/(g+z)-(2*g*gp-2*d)/W-(md+mg*gp)/(1+m))
    Bp=gp*u*u+2*g*u*up
    Sp=gp*u*u+(2*h*u+1)*up
    Vp=gp*u**3+(3*(g+2)*u*u+6*u+3)*up
    Dp=halfD*(2*up/(u+1)+Sp/S-Bp/B-Vp/V)
    slope=Dp+2*d*u**4+4*z*u**3*up
    if slope.lo>0:
        return "decreasing",slope
    return None,None


def coverage():
    widths=[I.unit*k//100 for k in (0,91,94,100)]
    todo=[(I.make(x,y),I(2,3),j,0) for j,(x,y) in enumerate(zip(widths,widths[1:]))]
    counts={}
    margins={}
    depth=0
    splits=0
    while todo:
        d,g,j,n=todo.pop()
        label,margin=classify(d,g,j)
        if label is not None:
            counts[label]=counts.get(label,0)+1
            if margin is not None:
                margins[label]=min(margins.get(label,margin.lo),margin.lo)
            depth=max(depth,n)
            continue
        assert n<46
        splits+=1
        split_d=3*(d.hi-d.lo)>g.hi-g.lo
        a=d if split_d else g
        m=(a.lo+a.hi)//2
        for i in (I.make(a.lo,m),I.make(m,a.hi)):
            todo.append((i if split_d else d,g if split_d else i,j,n+1))
    assert sum(counts.values())==splits+3
    return dict(leaves=counts,max_depth=depth,
                strict_lower={k:view(I.make(v,v),10)[0] for k,v in margins.items()})


def run():
    vals=[".01",".05",".1",".2",".3",".4",".5",".6",".65",".7",".8",".9",".92",
          ".93",".95",".98",".99",".999",".9999"]
    table=[tab(v) for v in vals]
    x,M,bias=maximum(I(1),I(1))
    end=dict(x=view(x,14),M=view(M,14),leading=view((1+M)/2,14),bias=view(bias,14))
    return dict(unit=I.unit,transition=crossing(),certification=coverage(),signals=table,strong_limit=end)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    doc=run()
    content=json.dumps(doc,indent=2)+"\n"
    path=here/"lead.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content
    print(doc["transition"],doc["certification"],doc["strong_limit"])
    for t in doc["signals"]:
        print(t["d"],t["x"],t["M"],t["leading"])
