"""Exact checks of entire stationary records, using rational matrix algebra."""
import json
import sys
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path

if not __debug__:
    raise ValueError("Run without -O.")
ROOT = Path(__file__).resolve().parent
ONE = F(1)


def col(n, c=1):
    return [F(c)]*n


def prod(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), F(0))


def trans(A):
    return list(map(list, zip(*A, strict=True)))


def mv(A, x):
    return [prod(row, x) for row in A]


def mm(A, B):
    return trans([mv(A, x) for x in trans(B)])


def diag(x):
    return [[t*int(i == j) for j in range(len(x))] for i, t in enumerate(x)]


def inv(A):
    n = len(A)
    a = [[F(t) for t in row+e] for row, e in zip(A, diag(col(n)), strict=True)]
    for i in range(n):
        j = next(j for j in range(i, n) if a[j][i])
        a[i], a[j] = a[j], a[i]
        a[i] = [v/a[i][i] for v in a[i]]
        for j in range(n):
            if i != j:
                a[j] = [x-a[j][i]*y for x, y in zip(a[j], a[i])]
    return [row[n:] for row in a]


def independent(basis, x):
    v = list(map(F, x))
    for pivot, line in basis.items():
        if v[pivot]:
            v = [a-v[pivot]*b for a, b in zip(v, line, strict=True)]
    for i, val in enumerate(v):
        if val:
            basis[i] = [t/val for t in v]
            return True
    return False


def all_words(T, P, weights, d, g):
    """Invariant span of pairs (candidate column, reference column)."""
    s2 = 1-d*d
    h = 1+g
    T0 = [[0, 2*h-s2], [-1, -2*h]]
    M0 = [[0, s2], [1, 0]]
    bases = [{}, {}]
    stack = [(i, col(len(T[i])), [ONE, F(0)]) for i in range(2)]
    while stack:
        i, x, u = stack.pop()
        assert prod(weights[i], x) == sum(u)
        if independent(bases[i], x+u):
            stack.append((i, mv(T[i], x), mv(T0, u)))
            stack.append((1-i, mv(P[1-i], x), mv(M0, u)))
    dims = []
    for i, basis in enumerate(bases):
        small = {}
        for line in basis.values():
            independent(small, line[:-2])
        assert len(small) == len(basis)
        dims.append(len(small))
    return dims


def opposite(A, p, q):
    return [[a*p[j]/q[i] for j, a in enumerate(row)] for i, row in enumerate(trans(A))]


@lru_cache(2048)
def log_unit(x):
    assert 1 <= x <= 2
    z = (x-1)/(x+1)
    n = 25
    val = 2*sum((z**i/i for i in range(1, 2*n, 2)), F(0))
    return val, val + 2*z**(2*n+1)/((2*n+1)*(1-z*z))


@lru_cache(4096)
def log_bounds(x):
    x = F(x)
    assert x > 0
    if x < 1:
        a, b = log_bounds(1/x)
        return -b, -a
    p = x.numerator.bit_length()-x.denominator.bit_length()
    if x < 2**p:
        p -= 1
    mantissa = x/2**p
    if mantissa.denominator.bit_length() > 120:
        # Enclose before powering, so nearly colliding poles stay inexpensive.
        q = 2**104
        a = log_unit(F((mantissa*q)//1, q))[0]
        b = log_unit(F(-((-mantissa*q)//1), q))[1]
    else:
        a, b = log_unit(mantissa)
    l, u = log_unit(F(2))
    return a+p*l, b+p*u


def pretty(lo, hi, digits=15):
    scale = 10**digits
    a = (lo*scale)//1
    b = -((-hi*scale)//1)
    def fmt(x):
        return ("-" if x < 0 else "") + str(abs(x)//scale) + "." + str(abs(x)%scale).zfill(digits)
    return [fmt(a), fmt(b)]


def edge_cost(x, y):
    if x < y:
        x, y = y, x
    if x == 0:
        return F(0), F(0)
    assert x >= y > 0
    l, r = log_bounds(x/y)
    return (x-y)*l, (x-y)*r


def cost_pairs(edges):
    scale = 10**32
    lo = hi = 0
    for a, b in edges:
        assert a >= 0 and b >= 0
        l, u = edge_cost(a, b)
        lo += (l*scale)//1
        hi -= (-u*scale)//1
    return F(lo, 2*scale), F(hi, 2*scale)


def verify(T, P, weights, d, g, direct=False):
    assert 0 < d < min(1, g)
    hidden, visible = [], []
    for k in range(2):
        p, q = weights[k], weights[1-k]
        assert sum(p) == 1 and min(p) > 0
        assert prod(p, mv(P[k], col(len(q)))) == 1
        for i in range(len(p)):
            assert sum(T[k][i])+sum(P[k][i]) == 0
            assert prod(p, trans(T[k])[i])+prod(q, trans(P[1-k])[i]) == 0
            for j in range(i):
                hidden.append((p[i]*T[k][i][j], p[j]*T[k][j][i]))
            if k == 0:
                for j in range(len(q)):
                    visible.append((p[i]*P[k][i][j], q[j]*P[1-k][j][i]))
    if direct:
        c = [mv(P[k], col(len(T[1-k]))) for k in range(2)]
        for i in range(2):
            assert mv(T[i], c[i]) == [2*(1+g)*(1-u)-(1-d*d) for u in c[i]]
            assert mv(P[i], c[1-i]) == col(len(c[i]), 1-d*d)
        fwd, rev = [2, 2], None  # reverse basis dimension not needed for equality
    else:
        t = [opposite(T[k], weights[k], weights[k]) for k in range(2)]
        s = [opposite(P[1-k], weights[1-k], weights[k]) for k in range(2)]
        fwd = all_words(T, P, weights, d, g)
        rev = all_words(t, s, weights, d, g)
    c1, c2 = cost_pairs(visible), cost_pairs(hidden)
    total = [x+y for x, y in zip(c1, c2)]
    u = [d*v for v in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    return dict(d=str(d), g=str(g), n=list(map(len, T)), fwd=fwd, rev=rev,
                sigma=pretty(*total), visible=pretty(*c1), hidden=pretty(*c2), U=pretty(*u),
                U_minus_sigma=pretty(u[0]-total[1], u[1]-total[0]))


def exact_sample(name, T, P, weights, d, g):
    return dict(name=name, weights=weights, T=T, P=P, checks=verify(T, P, weights, d, g))


def emit(name, data):
    buf = (json.dumps(data, default=str, indent=2, ensure_ascii=False)+"\n").encode()
    path = ROOT/name
    if '--write' in sys.argv:
        path.write_bytes(buf)
    else:
        assert path.read_text(encoding="utf-8").encode() == buf, name
    print(name, len(buf), "bytes, OK")
