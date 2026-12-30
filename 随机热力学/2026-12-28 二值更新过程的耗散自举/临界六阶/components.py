"""Rational cancellations for 分量.md and exact generator checks.
No optimizer, floating point arithmetic or external dependencies.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys

OUTPUT = Path(__file__).with_suffix(".json")


def pair(a, n=32):
    x = 10**n
    l, r = a[0]*x//1, -(-a[1]*x//1)
    assert l > 0 and 0 < r-l <= 2
    return [str(v//x)+"."+str(v%x).zfill(n) for v in (l, r)]


def sums(terms):
    terms = list(terms)
    return tuple(sum(t[i] for t in terms) for i in (0, 1))


def atanh(v, m=120):
    assert 0 <= v <= Q(1, 2)
    low = sum(v**(2*j+1)/(2*j+1) for j in range(m))
    return low, low+v**(2*m+1)/((2*m+1)*(1-v*v))


def mult(c, a):
    assert c >= 0
    return c*a[0], c*a[1]


def component(L, M, w, coeff):
    # Signed weights coeff and -coeff*w^2. Occupation mass coeff*(1-w^2).
    A, B = coeff, coeff*w*w
    mass = A-B
    u = (A*L-B*M)/mass
    v = w*(M-L)/(1-w*w)
    k = L+M-2*u
    assert 0 < v < u and 2*v < k
    assert (L-u)*(M-u) == v*v
    assert 2*mass*(k/4+v/2) > 0
    return dict(L=L, M=M, A=A, B=B, mass=mass, u=u, v=v, k=k)


def validate(data):
    N = len(data)
    n = 2*N
    S = [[Q(0)]*n for _ in range(n)]
    mu, alpha, delta, signed, cost, internal = [], [], [], {}, [], []
    L, M = data[0]["L"], data[-1]["M"]
    h = L+M-2
    a2 = (L-1)*(M-1)
    assert 0 < a2 < 1
    a = (M-1)*data[-1]["B"]/(data[0]["A"]*Q(1, 4)**N)
    assert a*a == a2 and 0 < 2*a < h
    residuals = [Q(0)]*4
    for j, row in enumerate(data):
        m, u, v, k = [row[t] for t in ("mass", "u", "v", "k")]
        l, r = row["L"], row["M"]
        signed[l] = signed.get(l, Q(0))+row["A"]
        signed[r] = signed.get(r, Q(0))-row["B"]
        d = u-1
        A = d*d-h*d+a2-v*v
        B = v*(2*d+k-h)
        for i, z in enumerate((A, d*A-v*B, A*A, B*B)):
            residuals[i] += m*z
        for s in (1, -1):
            i = 2*j+int(s < 0)
            mu.append(m/2)
            alpha.append(m*(u+s*v)/2)
            delta.append(m*(u-s*v)/2)
            S[i][i] = -u-k/2
            S[i][i^1] = k/2+s*v
            assert S[i][i^1] > 0
        cost.append(mult(4*m*v, atanh(v/u)))
        per = mult(2*m*v, atanh(2*v/k))
        internal.append(per)
    assert sum(mu) == sum(alpha) == sum(delta) == 1
    assert signed[L] == (M-1)/(M-L) and signed[M] == -(L-1)/(M-L)
    assert all(value == 0 for pole, value in signed.items() if L < pole < M)
    assert residuals[0] == residuals[1] == 0
    assert residuals[2] == residuals[3] and bool(residuals[2]) == (N > 1)
    for i in range(n):
        assert mu[i]*sum(S[i]) == -delta[i]
        assert sum(mu[j]*S[j][i] for j in range(n)) == -alpha[i]
    z = [Q(1)]*n
    for degree in range(2*n+2):
        assert sum(w*t for w, t in zip(mu, z)) == (
            signed[L]*(-L)**degree + signed[M]*(-M)**degree)
        z = [r[i]*z[i]+r[i^1]*z[i^1] for i, r in enumerate(S)]
    basecut = mult(4*a, atanh(a))
    baseint = mult(2*a, atanh(2*a/h))
    obsint = sums(internal)
    target, total = sums((basecut, baseint)), sums(cost+internal)
    if N > 1:
        assert obsint[0] > baseint[1] and total[0] > target[1]
    else:
        assert obsint == baseint and total == target
    return dict(B_phases=n, h=str(h), a=str(a), L=str(L), M=str(M),
                components=[{k: str(v) for k, v in r.items()} for r in data],
                fourth_order_square=str(residuals[2]), zero_residues=N-1,
                baseline_internal=pair(baseint), internal=pair(obsint),
                baseline=pair(target), cost=pair(total),
                derivative_checks=2*n+2)


def chain(n, H):
    w = Q(1, 4)
    distances = [Q(i, n)**H for i in range(n+1)]
    # Choose dimensionless poles with mean inverse time one.
    p = w**(2*n)
    L, M = 1+p/2, Q(3, 2)
    poles = [L+(M-L)*t for t in distances]
    rows = [component(l, r, w, w**(2*j)/(1-p))
            for j, (l, r) in enumerate(zip(poles, poles[1:]))]
    return validate(rows)


def variable_cross_rates():
    # A self-contained check of the two signs with nonconstant k_i.
    # This submodel is not claimed to satisfy a two-pole observation.
    n = 4
    g = [1, 1, -1, -1]
    u, v = Q(6, 5), Q(1, 8)
    S = [[Q(0)]*n for _ in range(n)]
    for i in range(2):
        for j in range(2, 4):
            c = Q((i+1)*(j+1), 8)
            S[i][j], S[j][i] = c+v/2, c-v/2
    for i in range(n):
        S[i][i] = -sum(S[i])-u+v*g[i]
    k = [sum(S[i][j]+S[j][i] for j in range(n) if g[i] != g[j]) for i in range(n)]
    var = sum(t*t for t in k)/4-(sum(k)/4)**2
    assert var > 0
    h, a = Q(3), Q(1, 3)
    d = u-1
    A = d*d-d*h+a*a-v*v
    B = [v*(2*d+t-h) for t in k]
    assert sum(t*s for t, s in zip(B, g)) == 0
    L = [[-t-int(i == j) for j, t in enumerate(r)] for i, r in enumerate(S)]
    def apply(M, x):
        return [sum(a*b for a, b in zip(row, x)) for row in M]
    def P1(M):
        l = apply(M, [1]*n)
        return [w-h*t+a*a for w, t in zip(apply(M, l), l)]
    f = P1(L)
    b = P1(list(zip(*L)))
    assert f == [A-t*s for t, s in zip(B, g)]
    assert b == [A+t*s for t, s in zip(B, g)]
    assert sum(x*y/4 for x, y in zip(f, b)) == A*A-sum(B)**2/16-v*v*var
    return dict(k=list(map(str, k)), variance=str(var), lost_term=str(v*v*var))


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("Run without options or --write.")
    data = {"cases": [chain(n, h) for n in (1, 2, 3, 5, 8, 12, 16)
                      for h in range(1, 2+int(n > 1))],
            "variance_control": variable_cross_rates()}
    if sys.argv[1:]:
        OUTPUT.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert data == json.loads(OUTPUT.read_bytes())
    print(len(data["cases"]), "exact networks,", sum(r["zero_residues"] for r in data["cases"]),
          "hidden pole cancellations,", sum(r["derivative_checks"] for r in data["cases"]),
          "rational moment tests.", data["variance_control"])
