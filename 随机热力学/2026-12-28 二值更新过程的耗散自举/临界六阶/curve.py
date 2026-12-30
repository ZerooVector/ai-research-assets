"""Monotonicity and slope bounds for the critical curve."""
import json
import sys
from pathlib import Path
from math import factorial
from closed_interval import I, Jet, ONE, ZERO, UNIT, iv, exponential

ERR = I(0,1)


def series(z,parity):
    # N/z^3, D/z^3, or (N-D)/z^4 on 0<=z<=4.
    j0 = int(parity==1)
    z = z/4
    p = Jet(ZERO)
    for j in range(60,j0-1,-1):
        p = p*z
        if parity==-1 or j%2==parity:
            p = p+2*4**(j-j0)*ONE/factorial(j+3)
    assert 4*61**2*4**61*UNIT<factorial(64)
    return p+Jet(ERR,ERR,ERR)


def exp_reduced(z):
    # (exp(z/2)-1)/z on [0,4].
    p = Jet(ZERO)
    z = z/4
    for j in range(60,-1,-1):
        p = p*z+4**j*ONE/(factorial(j+1)*2**(j+1))
    assert 2*61**2*4**61*UNIT<factorial(62)*2**62
    return p+Jet(ERR,ERR,ERR)


def satisfied(*args):
    return min(args)>0


def small(w):
    # C=z^2 c, H=z^2 h and Y=z l. T=z h R'/(2c+zc').
    z = Jet(w,ONE)
    d,b = series(z,0),series(z,1)
    k = (1+z*b/d).sqrt()
    km = b/(d*(k+1))
    f = exp_reduced(z)
    p = 1+z*f
    y = (f-km)/(p+k)
    x0 = 2*k*(p+1)/((k+1)*(p+k))
    R = f*(k+1)/(km*(p+1))
    h = y+4*y*y*x0/(1-z*z*y*y)
    c = f*y/(p+1)
    g = 2*c+z*c.first()
    if (km*(k+1)/y).d.b>=0:
        return False
    if not satisfied(y.v.a,(y+z*y.first()).v.a,k.d.a,(2*h+z*h.first()).v.a,
                     R.d.a,g.v.a):
        return False
    t = h*R.first()/g
    return satisfied((t+z*t.first()).v.a,(10-z*t*(1-z*z*c)).v.a)


def middle(w):
    z = Jet(w,ONE)
    q = 1/exponential(w/2)
    r = Jet(q,-q/2,q/4)
    u = r*r
    k = ((2-(2+2*z+z*z)*u)/(1-2*z*u-u*u)).sqrt()
    y = (1-k*r)/(1+k*r)
    G = 2*r*(k+1)/((1+k*r)*(1+r))
    R = (k+1)*(1-r)/((k-1)*(1+r))
    H = y*z+4*y*y/G
    if ((k*k-1)/y).d.b>=0:
        return False
    if not satisfied(k.d.a,y.d.a,-G.d.b,R.d.a,H.d.a):
        return False
    T = H*R.first()/(-G.first())
    return satisfied(T.d.a,(10-T*G).v.a)


def check(split,p):
    try:
        return split(p)
    except (ZeroDivisionError,ValueError):
        return False


def partition(test,a,b,n):
    # Binary tree. Leaves are enumerated left to right by their depths.
    result = []
    def visit(box,j):
        if check(test,box):
            result.append(j)
            return
        if j>=n:
            raise ArithmeticError((test.__name__,box,j))
        for half in box.split():
            visit(half,j+1)
    visit(iv(a,b),0)
    return result


def tail():
    # z >= 32. Here J=r H, G0=G/r, D=R'/r, r=exp(-z/2).
    eps = iv(0,"0.00000012")
    assert (1/exponential(iv(16))).b < eps.b
    r = Jet(eps,-eps/2,eps/4)
    v = Jet(iv(0,"0.000004"),iv("-0.000002",0),iv(0,"0.000001"))
    # v=z*r. v'=(1-z/2)r, v''=(z/4-1)r.
    assert 32*eps.b < v.v.b and 16*eps.b < -v.d.a and 8*eps.b < v.e.b
    q = iv(0,"0.00013")
    assert (32**2+2)*eps.b < q.b
    # d=(z^2-2z+2-2r^2)r in (0,q]. Its log derivative.
    iz = iv(0,"1/32")
    ii = Jet(iz,-iz.sq(),2*iz*iz.sq())
    D0 = 1-2*v*r-r*r*r*r
    aux = (2*ii-2*ii*ii+2*r*r*ii*ii)/(1-2*ii+(2-2*r*r)*ii*ii)
    dd = Jet(q,q*(aux.v-ONE/2),q*((aux.v-ONE/2).sq()+aux.d))
    assert dd.d.b <= 0 and D0.d.a >= 0
    k = (2-dd*r/D0).sqrt()
    # k'/r, keeping d/r already canceled, including one ordinary derivative.
    kp = dd*(1-aux+D0.first()/D0)/(2*k*D0)
    assert (1-aux.v).a>0 and kp.v.a>=0
    y = (1-k*r)/(1+k*r)
    assert (k/2-r*kp).v.a>0
    gcrit = k*kp*y-(k*k-1)*(k/2-r*kp)/((1+k*r)*(1+k*r))
    assert gcrit.v.b<0
    G0 = 2*(k+1)/((1+k*r)*(1+r))
    gm = G0/2-G0.first()
    D = ((k+1)/(k-1))/((1+r)*(1+r))-2*kp*(1-r)/((k-1)*(k-1)*(1+r))
    J = y*v+4*y*y/G0
    assert satisfied(gm.v.a,D.v.a,(J/2+J.first()).v.a)
    rt = J*D/gm
    assert satisfied((rt/2+rt.first()).v.a,(10-rt*G0).v.a)
    return {"raw_intervals_times_grid":{key:[w.a,w.b] for key,w in (
        ("-G'/r",gm.v),("R'/r",D.v),("rH'",(J/2+J.first()).v),
        ("rT'",(rt/2+rt.first()).v),("TG",(rt*G0).v),("Y^2 b_ratio_prime / r",gcrit.v))}}


def compute():
    ans = tail()
    ans.update({"grid":UNIT,"series_0_4":partition(small,0,4,22),
                "exp_4_32":partition(middle,4,32,22)})
    return ans


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("usage: python -B curve.py [--write]")
    answer = compute()
    p = Path(__file__).resolve().with_suffix(".json")
    if sys.argv[1:]:
        p.write_text(json.dumps(answer,separators=(",",":"))+"\n",
                     encoding="utf-8",newline="\n")
    assert json.loads(p.read_bytes()) == answer
    for name in ("series_0_4","exp_4_32"):
        print(name,len(answer[name]),"leaves, max depth",max(answer[name]))
    print("Tail inequalities verified.")
