"""Determinant threshold and polynomial signs for two observed statistics."""
import sys
from pathlib import Path
import json
from verify import log_bounds, pretty
from global_audit import Poly
from fractions import Fraction as Q
from math import comb
from collections import defaultdict

def poly_var(i):
    return Poly({tuple(int(k == i) for k in range(3)): Q(1)})

def tests(s,w):
    y = 1-s*s
    h = 1-y*w*w
    e = w+y*w*w
    p = w+w*w
    j = p+e
    b = w*w*(1+Q(2,3)*y*w)
    f = Q(2,3)+Q(2,15)*y
    a = w**3*(Q(4,3)+(1+y)*w+Q(2,3)*y*w*w)
    m = 2+(1+y)*w+s*s*p
    l = f*(1-s)*(m-Q(5,4)*h)*h-2*j*e*s-2*a*s**3+2*b*s*m
    q = -a*s*s+2*b*s*s*p-b*b*s*s
    R = h*(1+s*s*(1+Q(1,3)*y))-s*s*w*e
    return [(l+t*q)*R-b*j*j*(2*s+t*s*s) for t in [0,1]]

def bottom(y,w):
    h = 1-y*w*w
    e = w+y*w*w
    j = 2*w+(1+y)*w*w
    R = h*(1+(1-y)*(1+Q(1,3)*y+Q(1,5)*y*y))-w*e*(1-y)
    return R*(R-2*h+(1-y)**2*w*w)+2*y*j*j


def bern(P):
    I,J,K=map(max,zip(*P))
    assert K==0
    v=defaultdict(Q)
    for (a,b,k),z in P.items():
        for i in range(a,I+1):
            v[i,b]+=z*Q(comb(i,a),comb(I,a))
    out={}
    for i in range(I+1):
        for j in range(J+1):
            out[i,j]=sum(v[i,b]*Q(comb(j,b),comb(J,b)) for b in range(j+1))
    assert min(out.values()) > 0
    return dict(degrees=[I,J], count=len(out), minimum=str(min(out.values())))


def verify_boxes():
    y = poly_var(0)
    b0 = bottom(y,Q(2,5))
    assert all(i >= 1 for i,j,k in b0)
    lower = Poly({(i-1,j,k): c for (i,j,k),c in b0.items()})
    b1 = bottom((1+3*y)*Q(1,4),Q(50,147))
    endpoints = tests(y*Q(867,1000),poly_var(1)*Q(50,147))
    return [bern(u) for u in [lower,b1,*endpoints]]


def gap(d,g):
    # x+y in a single log. R0=Ds^2 is positive and >1 on this bracket.
    s2 = 1-d*d
    W = g*g-d*d
    J = (2*g+1+d*d)/W
    c = s2*s2/W
    q = [s2*(v/(2*d)-(g+1)/W)
         for v in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    assert q[0] > 0
    return [1-v*v-c*(1+v)-2*d*d*J*J for v in q[::-1]]


def bracket(d):
    den = 10**14
    lo,hi = 5*den//2,4*den
    while lo+1 < hi:
        k = (lo+hi)//2
        low,high = gap(d,Q(k,den))
        if low > 0:
            hi = k
        else:
            assert high < 0
            lo = k
    a,b = Q(lo,den),Q(hi,den)
    left,right = gap(d,a),gap(d,b)
    assert left[1] < 0 < right[0]
    return dict(d=str(d),g=pretty(a,b,14),left=pretty(*left,23),right=pretty(*right,23))


def main():
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use without -O. Optional --write.")
    row = verify_boxes()
    points = [Q(i,1000) for i in (10,50,100,200,300,400,500,600,700,800,900,950,980,990,999)]
    data = dict(coefficients=row, roots=[bracket(d) for d in points])
    path = Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data, indent=2)+"\n",encoding="utf8",newline="\n")
    assert json.loads(path.read_bytes()) == data
    print(sum(v["count"] for v in row),"Bernstein coefficients,",len(points),"root brackets passed.")


if __name__ == "__main__":
    main()
