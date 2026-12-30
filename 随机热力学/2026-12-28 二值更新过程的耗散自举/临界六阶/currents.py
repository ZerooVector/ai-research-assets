"""Outward bounds for one positive and one negative cross current."""
from functools import lru_cache
import sys
import json
from hashlib import sha256
from pathlib import Path
from math import factorial
from closed_interval import I,ONE,ZERO,UNIT,iv

A0 = iv("11/13")
B0 = iv("1/3")
Y0 = iv("1/4")
Y1 = iv("0.86")
HALF = ONE/2


@lru_cache(maxsize=150000)
def reduced(u):
    # atanh(x)/x at x=u/UNIT, 0<=x<=.9, by half angle and Taylor.
    assert 0<=u<=9*UNIT//10
    if not u:
        return ONE
    x = I(u,u)
    k = 1+(1-x.sq()).sqrt()
    z = (x/k).sq()
    assert z.b*5<=2*UNIT
    # Positive series, 88 terms plus a geometric upper bound.
    a,b,t = z.a,z.b,88
    s = h = UNIT
    low = hi = 0
    for j in range(t):
        low += s//(2*j+1)
        hi += h//(2*j+1)+1
        s = s*a//UNIT
        h = h*b//UNIT+1
    hi += 2*h
    return 2*I(low,hi)/k


def L(x):
    return I(reduced(x.a).a,reduced(x.b).b)


def W(x):
    return 1/(1+(1-x.sq()).sqrt())


@lru_cache(maxsize=32768)
def u0(w):
    # U=(1-y^2)atanh(y)/y, endpoint 1 interpreted by continuity.
    if w<9*UNIT//10:
        return (1-I(w,w).sq())*reduced(w)
    if w==UNIT:
        return ZERO
    # atanh(y)=atanh(.8)+atanh((y-.8)/(1-.8*y)).
    # Iterate interval transforms until the last argument is <= .9.
    q = I(w,w)
    a = 4*ONE/5
    s = ZERO
    u = q
    while u.b>9*UNIT//10:
        s += a*L(a)
        u = (5*u-4)/(5-4*u)
    return (1-q.sq())*(s+u*L(u))/q


@lru_cache(maxsize=32768)
def on_y(a,b):
    y = I(a,b)
    c,e = y.point(False),y.point(True)
    cap = I(max((3*HALF+4*c/3).a,(3*c).a),
            max((3*HALF+4*e/3).b,(3*e).b))
    m = I(min((c/(3*HALF+4*c/3)).a,B0.a),
          min((e/(3*HALF+4*e/3)).b,B0.b))
    U = I(u0(b).a,u0(a).b)
    A = 1-y.sq()
    # P_+ + (1-7(1+y)/2)Q_+ -12(1+y)^2 at m.
    # y/cap inverse is continuous, so no division by y.
    rhs = 2+2*y.sq()+4*cap+(cap-5*HALF-7*y/2)*(4*U+2*A*L(m)/cap)-12*(1+y).sq()
    target = (5*A*(1+y)-y*rhs)/(1-m*W(m))
    assert target.b>0
    return A,U,target,(1/cap).b,(2/(1+y.sq())).b


@lru_cache(maxsize=32768)
def sinh_series(t):
    # Upper bounds for D(x)/x^3 and lower bounds for f(x)/x^2.
    # D=2(sinh x-x), f=1-(1+x)exp(-x), 0<=x<=2.
    assert 0<=t<=2*UNIT
    x = I(t,t)
    u = ONE
    d = ZERO
    for j in range(0,32,2):
        d += 2*u/factorial(j+3)
        u *= x*x
    r = 4*u/factorial(35)
    # f(x)/x^2 = integral_0^1 v exp(-vx) dv. Odd Taylor truncation.
    f = ZERO
    for j in range(25,-1,-1):
        f = ONE/(factorial(j)*(j+2))-x*f
    return (d+r).b,f.a


def excluded_small(y,p,q,c,d,B,D):
    # c=yp,d=yq. Scaled log lengths l/y, n/y, midpoint and half-gap.
    a = 4*L(y)
    u = p*B
    v = q*D
    l = a+2*u
    n = I(max(0,(a-2*v).a),max(0,(a-2*v).b))
    m = (l+n)/2
    g = u+v
    th = ((1-y)/(1+y)).sq()
    z = th*(1-c)/(1+c)
    t = th*(1+d)/(1-d)
    root = (z*t).sqrt()

    def dh(j):
        b0,f0 = sinh_series((y*j).b)
        return j.sq()*j*I(b0,b0),j.sq()*I(f0,f0)
    dl,fl = dh(l)
    dn,fn = dh(n)
    dm,_ = dh(m)
    # Negative series use just their first nonzero terms.
    cross = dm-(m+2*g/3)*g.sq()
    h = 36*z*dl+t*dn+12*root*cross-(6*fl+fn).sq()*(1+y).sq()/4
    return h.b<0


def excluded_large(y,c,d,B,D):
    r = (1-c)/(1+c)
    t = (1+d)/(1-d)
    gap = 2*(c*B+d*D)
    h = 2*(36*r+t+6*t*(2-gap))-49
    if h.b<0:
        return True
    if y.b>Y1.b:
        return False
    th = ((1-y)/(1+y)).sq()
    a = 4*y*L(y)
    g = 6*r*(1+a+2*c*B)+t*(1+a-2*d*D)-7
    return (h-th*((6*r+t).sq()+g.sq()/(1-th))).b<0


def check(y,p,q):
    A,U,target,u,v = on_y(y.a,y.b)
    if p.a>u or q.a>v:
        return 1
    p = I(p.a,min(u,p.b))
    q = I(q.a,min(v,q.b))
    c,d = y*p,y*q
    if c.a>B0.b or d.a>A0.b:
        return 1
    c,d = I(c.a,min(c.b,B0.b)),I(d.a,min(d.b,A0.b))
    B,D = L(c),L(d)
    # Multiply the desired inequality by pq and divide by y.
    delta = 2*A*(B-D)-A*(5+7*y)*(p*B+q*D)-target*(p*W(c)+q*W(d))
    # Near either axis, pq/(p+q) <= min(p,q), including the limit 0.
    if (4*(1+U)+I(0,min(p.b,q.b))*delta).a>0:
        return 2
    h = 4*(1+U)*(p+q)+p*q*delta
    if h.a>0:
        return 2
    if y.b<=Y0.b:
        if excluded_small(y,p,q,c,d,B,D):
            return 3
    elif excluded_large(y,c,d,B,D):
        return 4
    return 0


def verify(a,b,level=72):
    tree = sha256()
    counts = [0]*5
    max_depth = 0
    def visit(dim,j):
        nonlocal max_depth
        y,p,q = dim
        answer = check(y,p,q)
        tree.update(bytes((answer,)))
        if answer:
            counts[answer] += 1
            max_depth = max(max_depth,j)
            return
        if j>=level:
            raise ArithmeticError([j,dim])
        k = max(range(3),key=lambda i:(dim[i].b-dim[i].a)*(6,4,2)[i])
        counts[0] += 1
        for part in dim[k].split():
            visit(dim[:k]+(part,)+dim[k+1:],j+1)
    visit((iv(a,b),I(0,(2*ONE/3).b),I(0,2*UNIT)),0)
    return {"bounds":[str(a),str(b)],"split_skip_direct_small_large":counts,
            "max_depth":max_depth,"tree_sha256":tree.hexdigest()}


def countercheck():
    # Sample illustrating why the one-edge test alone in (3) is insufficient.
    y,c,d = iv("0.7"),iv("0.27"),iv("0.79")
    p,q = c/y,d/y
    A,U,tgt,cap,lim = on_y(y.a,y.b)
    assert p.b<cap and q.b<lim and c.b<B0.a and d.b<A0.a
    B,D = L(c),L(d)
    gap = 4*(1+U)*(1/p+1/q)+2*A*(B-D)-A*(5+7*y)*(p*B+q*D)-tgt*(p*W(c)+q*W(d))
    assert gap.b<0 and excluded_large(y,c,d,B,D)
    # Compare one-edge and joint forms directly in the original variables.
    w = ((1-y)/(1+y)).sq()
    z,t = w*(1-c)/(1+c),w*(1+d)/(1-d)
    l,n = 4*y*L(y)+2*c*B,4*y*L(y)-2*d*D
    def f(z,l):
        return 1-(1+l)*z
    def diag(z,l):
        return 1-z.sq()-2*z*l-f(z,l).sq()/(1-w)
    h = 1-z*t-(z+t)*l+t-z-f(z,l)*f(t,n)/(1-w)
    z0,t0 = diag(z,l),diag(t,n)
    joint = 36*z0+t0+12*h
    assert z0.a>0 and t0.a>0 and joint.b<0
    return {key:[v.a,v.b] for key,v in (
        ("target_gap",gap),("positive",z0),("negative",t0),("joint",joint))}


def compute():
    cuts = ("0","1/4","0.5","0.86","1")
    ans = {"scale":UNIT,"control":countercheck(),"boxes":[]}
    for a,b in zip(cuts,cuts[1:]):
        obj = verify(a,b)
        ans["boxes"].append(obj)
        print(a,b,obj["split_skip_direct_small_large"],flush=True)
    return ans


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("usage: python -B currents.py [--write]")
    answer = compute()
    p = Path(__file__).resolve().with_suffix(".json")
    if sys.argv[1:]:
        p.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf-8",newline="\n")
    assert json.loads(p.read_bytes()) == answer
    print("All matched pairs verified.")
