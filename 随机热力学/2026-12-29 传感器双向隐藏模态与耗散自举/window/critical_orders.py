"""Single-integral order near the critical rate. Integer enclosures at sample signals."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import json
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from count_tilt import I, pos, view
from verify import log_bounds


def atanh(v):
    a=F(v.lo,I.unit)
    b=F(v.hi,I.unit)
    return I(log_bounds((1+a)/(1-a))[0]/2,log_bounds((1+b)/(1-b))[1]/2)


def params(d,g):
    z=d*d
    r=1-z
    W=g*g-z
    h=g+1
    X=(atanh(d)+atanh(d/g))/d
    m=r*(X-g/W)
    return z,r,W,h,X,m


def bifurcation(d):
    lo,hi=2*I.unit,3*I.unit
    def eq(g):
        z,r,W,h,X,m=params(d,g)
        return m*m+4*z*h*(g+z)/W**2-1
    pos(eq(I(2)),-eq(I(3)))
    for _ in range(72):
        mid=(lo+hi)//2
        val=eq(I.make(mid,mid))
        if val.lo>0:
            lo=mid
        elif val.hi<0:
            hi=mid
        else:
            step=1
            while eq(I.make(mid-step,mid-step)).lo<=0 or eq(I.make(mid+step,mid+step)).hi>=0:
                step*=2
            lo=max(lo,mid-step)
            hi=min(hi,mid+step)
            break
    pos(eq(I.make(lo,lo)),-eq(I.make(hi,hi)))
    return I.make(lo,hi)


def sample(val):
    d=I(F(val))
    g=bifurcation(d)
    z,r,W,h,X,m=params(d,g)
    u=2*(g+z)/(W*(1+m))
    H=g*g+z+2*g*z
    Z=H+2*g*r*(1+u)-z*r*u*u
    q=(H+z*r*u*(u+2))/Z
    n=(W-2*z*u*h-z*r*u*u)/(W*Z)
    P=(g+q)/W
    J=h*P-1+n*r
    D=1+r*(X-P-n)
    Y=z*J+r*(g*P-1+n*(g-z))
    a=H+z*r*u*(2+u)
    b=H-2*g*r/u+r/u**2
    w=b/(a+b)
    beta=n*W
    A=z*J*J/D
    pos(Z,q,n,D,2-D,a,b,w,1-w,1-beta,1-q,J,Y)
    def deriv(q1,n1):
        p1=(1+q1-2*g*P)/W
        d1=r*(-1/W-p1-n1)
        j1=P+h*p1+r*n1
        y1=z*j1+r*(P+g*p1+(g-z)*n1+n)
        m1=q1-n1*H-2*n*(g+z)-2*z*u*j1+z*u*u*d1
        p2=q1+n1*H+2*n*(g+z)-2*y1/u-d1/u**2
        return m1,p2
    m1,p1=deriv(0,0)
    H1=w*m1+(1-w)*p1
    n1=(m1-p1)/(a+b)
    l1,l2=deriv(0,n1)
    pos(l1,l2,H1)
    if F(val)<=F(".4"):
        ds=deriv(0,-2*g*n/W)
        scheme="constant beta"
    elif F(val)>=F(".98"):
        ds=deriv(0,0)
        scheme="constant n"
    else:
        eta=F(".065") if F(val)<F(".48") else (F(".05") if F(val)<F(".8") else (
            F(".04") if F(val)<F(".9") else F(".02")))
        ds=deriv(r*4/5,-I(eta))
        scheme="linear"
    pos(*ds)
    errors=[l1-H1,l2-H1,J-u*D,u*Y-(2-D),q-n*H-A,q+n*H-Y**2/(2-D)]
    for e in errors:
        assert e.lo<=0<=e.hi
    equal=A/H1
    lower=(1-w)*equal
    return dict(d=val,g=view(g,15),q=view(q,13),n=view(n,13),omega=view(w,13),
                A=view(A,13),scheme=scheme,derivatives=[view(t,13) for t in ds],
                H=view(H1,13),n_slope=view(n1,13),lower=view(lower,12),upper=view(equal,12),
                public_lower=view(A/ds[1],12),
                public_upper=view(A/I.make(min(t.lo for t in ds),min(t.hi for t in ds)),12))


def determinant():
    # Degrees in g,z,u <=6 after clearing W*u^2. Test 7 distinct values each.
    tested=0
    for g,z,u in product(range(2,9),range(-3,4),range(1,8)):
        r=1-z
        H=g*g+z+2*g*z
        W=g*g-z
        f=W-2*z*(g+1)*u-z*r*u*u
        a=H+z*r*u*(2+u)
        e=W*u*u-2*(g+z)*u+r
        b=H*u*u-2*r*g*u+r
        assert b==z*(g+1)**2*u**2+r*(g*u-1)**2
        delta=z*(g+1)*u*u-W*u+g+z
        partner=-g*g*u-2*g*u*z+g*r-u*u*z*r+u*z*z-2*u*z
        assert f*b+a*e==2*delta*partner
        tested+=1
    return tested


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    grid=[".01",".05",".1",".2",".3",".4",".5",".6",".65",".7",".8",".9",".95",".98",".99",".999",".9999"]
    vals=[sample(t) for t in grid]
    for x in vals:
        print(x["d"],x["lower"],x["upper"],x["n_slope"],x["derivatives"])
    result=dict(unit=I.unit,grid_identity=determinant(),signals=vals)
    content=json.dumps(result,indent=2)+"\n"
    path=here/"critical_orders.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content
