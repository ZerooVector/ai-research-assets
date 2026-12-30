"""Rational certificate for the scalar curvature test in 两相最优.md.

Variables in the polynomial computation are D=d**2, z=eta, q and t=T.
No transcendental evaluation or floating point path in this proof.
"""
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from math import comb, prod
from pathlib import Path
import json
import sys


class P(dict):
    """Integer polynomials. A monomial is the sorted string of its letters."""
    def __init__(self, arg=0):
        if isinstance(arg, int):
            arg = {"": arg}
        if isinstance(arg, str):
            arg = {arg: 1}
        super().__init__((k, v) for k, v in arg.items() if v)

    def __add__(self, rhs):
        z = defaultdict(int, self)
        for m, v in P(rhs).items():
            z[m] += v
        return P(z)

    __radd__ = __add__

    def __neg__(self):
        return P({k: -v for k, v in self.items()})

    def __sub__(self, rhs):
        return self+(-rhs)

    def __rsub__(self, lhs):
        return (-self)+lhs

    def __mul__(self, rhs):
        z = defaultdict(int)
        for (m, v), (n, w) in product(self.items(), P(rhs).items()):
            z["".join(sorted(m+n))] += v*w
        return P(z)

    __rmul__ = __mul__

    def __pow__(self, n):
        assert n >= 0
        return prod([self]*n, start=P(1))

    def coeff(self, x, n):
        return P({m.replace(x, ""): v for m, v in self.items() if m.count(x)==n})

    def diff(self, x):
        return P({m.replace(x, "", 1): v*m.count(x)
                  for m, v in self.items() if x in m})

    def degree(self, x):
        return max(m.count(x) for m in self)

    def eval2(self, x, a, b):
        # b^2 p(...,a/b,...)
        assert self.degree(x) <= 2
        return sum(self.coeff(x, i)*a**i*b**(2-i) for i in range(3))


def endpoints():
    D, z, q, t, y = map(P, "Dzqty")
    R = q+q*q-D*z*z
    Z = (1+q)**2-D*z*z
    F = R*(4-t*t)-z*D*(z+q)**2*(2-t)-z*(D*z+q)**2*(2+t)
    raw = F.diff("q")*Z-F.diff("t")*(1-D)*z
    A = 1+q
    numerator = raw.eval2("t", (2-D*y)*A-z*q, A)
    assert not numerator.coeff("D", 0)
    L = P({m.replace("D", "", 1): v for m, v in numerator.items()})
    assert D*L == numerator
    assert L.coeff("y", 2) == -D*A*A*(2*q+1)*Z
    lo = L.eval2("y", 4*A**3-3*z*q*A*A-z**3, 3*A**3)
    hi = L.eval2("y", 2*A-z*q, A)
    # Remove only the common positive factor A^2, checked by remultiplication.
    def divide(poly):
        work = poly
        out = P()
        for j in range(poly.degree("q")-2, -1, -1):
            term = work.coeff("q", j+2)*q**j
            out += term
            work -= term*A*A
        assert not work and out*A*A == poly
        return out
    return divide(lo), divide(hi)


def bernstein(poly, bounds):
    variables = "Dzq"
    assert all(set(m) <= set(variables) for m in poly)
    shape = tuple(poly.degree(x) for x in variables)
    terms = {tuple(m.count(x) for x in variables): Q(v) for m, v in poly.items()}
    for axis, ((left, right), n) in enumerate(zip(bounds, shape)):
        # Bernstein control values of (left+(right-left)x)^k at degree n.
        w = {(k, i): sum(comb(k, j)*left**(k-j)*(right-left)**j
                         * Q(comb(i, j), comb(n, j)) for j in range(min(k, i)+1))
             for k in range(n+1) for i in range(n+1)}
        out = defaultdict(Q)
        for powers, val in terms.items():
            for i in range(n+1):
                key = powers[:axis]+(i,)+powers[axis+1:]
                out[key] += val*w[powers[axis], i]
        terms = out
    assert len(terms) == prod(n+1 for n in shape)
    scale, where = min((v, m) for m, v in terms.items())
    zeros = [list(m) for m, v in terms.items() if not v]
    corner = shape==(2, 8, 9) and bounds[0][1]==Q(1, 4)
    assert scale>=0 and zeros==([[0, 8, 0]] if corner else [])
    table = "\n".join(str(terms[m]) for m in sorted(terms))
    return {"box": [[str(l), str(h)] for l, h in bounds], "degrees": list(shape),
            "count": len(terms), "zero_indices": zeros, "minimum": str(scale),
            "index": list(where), "min_positive": str(min(v for v in terms.values() if v>0)),
            "sha256_lex": sha256(table.encode("ascii")).hexdigest()}


def certificate():
    a, b, c = Q(1, 4), Q(1, 2), Q(2, 3)
    boxes = [((0, 1), (0, b), (0, b)),
             ((0, 1), (b, c), (a, b)),
             ((0, a), (b, c), (0, a))]
    return {name: [bernstein(poly, box) for box in boxes]
            for name, poly in zip(("Ylow", "Yhigh"), endpoints())}


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B curvature.py [--write]")
    data = certificate()
    path = Path(__file__).resolve().with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert json.loads(path.read_bytes()) == data
    for name, rows in data.items():
        print(name, sum(r["count"] for r in rows), "nonnegative Bernstein coefficients,",
              "minima", *(r["minimum"] for r in rows))
