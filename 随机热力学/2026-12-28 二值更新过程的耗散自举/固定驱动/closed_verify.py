"""A rational certificate over every finite one-sided model at q=1/20."""
from fractions import Fraction as Q
from pathlib import Path
from math import isqrt
import json
import sys

ROOT = Path(__file__).resolve().parent
a = Q(19,21)
S = 10**24


def logbound(x):
    assert x>0
    k = 0
    while x>2:
        x /= 2
        k += 1
    while x<1:
        x *= 2
        k -= 1
    lo,hi = reduced(x)
    return (lo+k*L2,hi+k*H2) if k>=0 else (lo+k*H2,hi+k*L2)


def reduced(x):
    assert 1<=x<=2
    u,v = x.numerator-x.denominator,x.numerator+x.denominator
    lo,hi = u*S//v,-(-u*S//v)
    l=h=0
    for j in range(27):
        l += 2*lo//(2*j+1)
        h += -(-2*hi//(2*j+1))
        lo = lo*u*u//(v*v)
        hi = -(-hi*u*u//(v*v))
    assert 9*S<4*55*3**55
    return Q(l,S),Q(h+1,S)


L2,H2 = reduced(Q(2))


def conjugate(B):
    # Find the zero of 1/y - 1 - log(y) - B. The float could be
    # replaced by any suggestion. Both endpoints are checked from scratch.
    import math
    l,h = 1.e-5,1000.
    for _ in range(60):
        m = (l+h)/2
        if 1/m-1-math.log(m)>float(B):
            l = m
        else:
            h = m
    c = round(m*10**12)
    l,h = Q(c-4,10**12),Q(c+4,10**12)
    assert l>0
    assert 1/l-1-logbound(l)[1]>B
    assert 1/h-1-logbound(h)[0]<B
    # At the unique maximizer D = y + 1/y - 2.
    u = h+1/l-2
    return Q(-(-u*S//1),S)


def values(rec):
    n = rec['n']
    x = [Q(-1577,1000)+Q(2683*i,1000*n) for i in range(n+1)]
    A,B = [[Q(str(v)) for v in rec[k]] for k in ('A','B')]
    assert n+1==len(A)==len(B)
    slope = Q(str(rec['slope']))
    step = x[1]-x[0]
    for i in reversed(range(n)):
        d = (A[i+1]-A[i])/step
        assert d>=0
        q = Q(isqrt(4*d*S*S//1),S)
        low,high = A[i+1]-q, A[i]+q
        assert low<=high
        db = min(high,max(low,(B[i+1]-B[i])/step))
        B[i] = B[i+1]-step*db
    while x[-2]>=1/a:
        x.pop()
        A.pop()
        B.pop()
    z = 1/a
    u = (z-x[-2])/(x[-1]-x[-2])
    A[-1],B[-1] = [(1-u)*w[-2]+u*w[-1] for w in [A,B]]
    x[-1] = z
    return x,A,B,slope


def G(z):
    return -2*z-a*(1+z*z)


def check(rec):
    x,A,B,slope = values(rec)
    assert x[0]<-1/a and G(x[0])<0 and x[-1]==1/a
    t = [1-a*u for u in x]
    assert min(t)>=0
    g = [G(u) for u in x]
    d = list(map(conjugate,B))
    left = [j*f-v*c-slope*u for u,j,f,v,c in zip(x,g,A,t,d)]
    best = None
    limiting = None
    for i in range(len(x)-1):
        h = x[i+1]-x[i]
        da = A[i+1]-A[i]
        db = B[i+1]-B[i]
        assert h>0 and da>=0
        for y in A[i:i+2]:
            assert (h*y-db)**2<=4*da*h
        lower = (-(g[i+1]-g[i])*da+a*h*h*A[i]+(t[i+1]-t[i])*(d[i+1]-d[i]))
        val = min(left[i:i+2])+min(0,lower)/4
        if best is None or val<best:
            best,limiting = val,i
    def fmt(q):
        z = q*10**14//1
        return f"{z//10**14}.{z%10**14:014d}"
    return dict(cells=rec['n'],verified_cells=len(x)-1,weakest=limiting,
                per_visit=fmt(best),original_clock=fmt(best*7/20))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit("python -B closed_verify.py [--write]")
    data = json.loads((ROOT/'closed_input.json').read_bytes(),parse_float=str)
    out = [check(r) for r in data]
    print(out)
    dest = ROOT/'closed.json'
    text = json.dumps(out,indent=2)+'\n'
    if sys.argv[1:]:
        dest.write_text(text,encoding='utf8',newline='\n')
    else:
        assert dest.read_text(encoding='utf8')==text
