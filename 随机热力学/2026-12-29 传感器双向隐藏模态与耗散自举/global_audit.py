"""Exact re-expansion without interpolation. The input is global_check.json."""
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import comb
from pathlib import Path


class Poly(dict):
    def __init__(self, x):
        super().__init__(x if isinstance(x, dict) else {(0, 0, 0): Q(x)})

    def __add__(self, x):
        v = self.copy()
        for k, a in Poly(x).items():
            v[k] = v.get(k, 0)+a
        return Poly({k: a for k, a in v.items() if a})

    __radd__ = __add__

    def __mul__(self, x):
        out = defaultdict(Q)
        for (i, j, k), a in self.items():
            for (r, p, l), b in Poly(x).items():
                out[i+r, j+p, k+l] += a*b
        return Poly({k: v for k, v in out.items() if v})

    __rmul__ = __mul__

    def __neg__(self):
        return self*(-1)

    def __sub__(self, x):
        return self+(-x)

    def __rsub__(self, x):
        return -self+x

    def __pow__(self, n):
        assert n >= 0
        return Poly(1) if not n else self*(self**(n-1))


def build(n):
    s, w, t = (Poly({k: Q(1)}) for k in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    y = 1-s*s
    u = s+t
    h = 1-y*w*w
    e = w+y*w*w
    p = w+w*w
    j = p+e
    b = w**2+Q(2, 3)*y*w**3
    # y*a = e^2-b*h. Divide each coefficient in w and t by 1-s^2.
    numerator = e*e-b*h
    a = Poly(0)
    while numerator:
        (i, l, m) = max(numerator)
        assert i >= 2
        term = Poly({(i-2, l, m): -numerator[i, l, m]})
        a = a+term
        numerator = numerator-y*term
    if n < 1:
        scale = 1+s
        f = Poly(1) if n < 0 else scale
        r = h*(1+(s if n < 0 else s*s))-w*e*s*s
    else:
        scale = Poly(1)
        logs = sum(y**i*Q(1, 2*i+1) for i in range(n))
        f = 1-s*s*sum(y**i*Q(1, 2*i+3) for i in range(n-1))-y**(n-1)*Q(1, 2*n+1)
        r = h+s*s*(h*logs-w*e)
    m = 2+(1+y)*w
    z = f*h*(h+(1-s)*t*(m+p*s*s-Q(5, 4)*h))
    z += scale*(s*s*(b*h-u*u*a) - j*(y*j+2*s*u*e)
                + b*s*t*(2*m+2*s*u*p-b*s*t))
    return z*r - j*j*(h*y*f+scale*b*(s*s*(1+2*s*t+t*t)+2*s*t*y))


def global_audit(box):
    a, b = map(Q, box["w_max"])
    lo = Q(box["s_min"])
    assert 0 <= lo < 1
    power = build(box["case"])
    ns, nw, nt = box["degrees"]
    assert list(map(max, zip(*power))) == [ns, nw, nt]
    assert (ns+1)*(nw+1)*(nt+1) == box["count"]
    # tensor product power -> Bernstein via binomial moments
    h = defaultdict(Q)
    for (m, j, k), z in power.items():
        for i in range(ns+1):
            # coefficient of s^m on [lo,1] via the m-th blossom
            c = sum(comb(i, l)*comb(ns-i, m-l)*lo**(m-l)
                    for l in range(min(m, i)+1))/comb(ns, m)
            h[i, j, k] += c*z
    v = defaultdict(Q)
    for (i, j, m), z in h.items():
        for k in range(m, nt+1):
            v[i, j, k] += z*Q(comb(k, m), comb(nt, m))
    # Expand (a+b sqrt(2))^j by parity.
    scale = [[sum(comb(j, l)*a**(j-l)*b**l*2**(l//2)
                  for l in range(parity, j+1, 2)) for parity in (0, 1)]
             for j in range(nw+1)]
    msg = bytearray()
    zeros = []
    for i in range(ns+1):
        for j in range(nw+1):
            for k in range(nt+1):
                r, q = (sum(v[i, m, k]*Q(comb(j, m), comb(nw, m))*scale[m][l]
                            for m in range(j+1)) for l in (0, 1))
                if not r and not q:
                    zeros.append([i, j, k])
                elif r >= 0:
                    assert q > 0 or r*r > 2*q*q
                else:
                    assert q > 0 and 2*q*q > r*r
                msg.extend(f"{i} {j} {k} {r} {q}\n".encode("ascii"))
    assert zeros == box["zeros"]
    assert sha256(msg).hexdigest() == box["sha256"]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    rows = json.loads(Path(__file__).with_name("global_check.json").read_bytes())["boxes"]
    for row in rows:
        global_audit(row)
    print("Power basis audit:", sum(row["count"] for row in rows), "entries verified.")
