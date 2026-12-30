"""Exact finite graph checks on the argument in 频谱约束.md.
Independent Fraction matrix computations. No numerical linear algebra.
"""
from fractions import Fraction as Q
from itertools import product

def tr(M):
    return [list(r) for r in zip(*M)]


def plus(M, N, s=1):
    assert len(M) == len(N) and len(M[0]) == len(N[0])
    return [[a+s*b for a, b in zip(x, y)] for x, y in zip(M, N)]


def mul(M, N):
    assert len(M[0]) == len(N)
    return [[sum(a*b for a, b in zip(r, c)) for c in tr(N)] for r in M]


def diag(x):
    return [[Q(z) if j == i else Q(0) for j in range(len(x))] for i, z in enumerate(x)]


def inv(M):
    n = len(M)
    T = [r+s for r, s in zip(M, diag([1]*n))]
    for i in range(n):
        assert T[i][i] > 0
        T[i] = [t/T[i][i] for t in T[i]]
        for j in range(n):
            if j != i:
                T[j] = [a-T[j][i]*b for a, b in zip(T[j], T[i])]
    assert [r[:n] for r in T] == diag([1]*n)
    return [r[n:] for r in T]


def energy(A, p):
    return sum(p[i]*p[j]*v for i, r in enumerate(A) for j, v in enumerate(r))


def graph(z, edges, eta):
    x = [-Q(1), Q(1)]+z
    H = diag([0]*len(z))
    source = [0]*len(x)
    for i, j, c in edges:
        t = c*(x[i]-x[j])
        source[i] += t
        source[j] -= t
        if i > 1:
            H[i-2][i-2] += c
        if j > 1:
            H[j-2][j-2] += c
        if min(i, j) > 1:
            H[i-2][j-2] -= c
            H[j-2][i-2] -= c
    assert source == [-Q(3, 2), Q(3, 2)]+[0]*len(z)
    B, X = inv(H), diag(z)
    J = plus(B, mul(X, mul(B, X)), -eta)
    M = plus(H, mul(X, mul(H, X)), -eta)
    HX = mul(H, X)
    check = plus(H, mul(HX, mul(inv(M), tr(HX))), eta)
    assert check == inv(J)
    v = [u*u-u**4 for u in x]
    q = [t*(t*t-1)+2*(1-t*t) for t in x]
    C = Q(-21, 16)
    cp, cp2, ss, ss2, ds = [Q(0)]*5
    for i, j, c in edges:
        dx, dq, dv = x[i]-x[j], q[i]-q[j], v[i]-v[j]
        w = x[j]*q[i]-x[i]*q[j]-C*dx
        cp += c*dq*(x[i]*v[i]-x[j]*v[j])
        cp2 += c*w*dv
        ss += c*x[i]*x[j]*dv*dv
        ss2 += c*(x[i]*v[i]-x[j]*v[j])**2
        ds += c*(dq*dq+eta*w*w/(1-eta*x[i]*x[j]))
    assert cp == cp2 and ss == ss2 and energy(check, q[2:]) <= ds
    return B, J, energy(check, q[2:])


def run():
    # Two branches in parallel, equal-potential edge, long jump, loop.
    z = [-Q(1, 2), -Q(1, 2), Q(0), Q(1, 3), Q(3, 4)]
    paths = [[0, 2, 4, 6, 1], [0, 3, 5, 6, 1],
             [0, 2, 5, 1], [0, 1]]
    xs = [-Q(1), Q(1)]+z
    edges = [(2, 3, Q(901))]
    for path, current in zip(paths, (Q(1, 2), Q(1, 4), Q(1, 4), Q(1, 2))):
        for i, j in zip(path, path[1:]):
            edges.append((i, j, current/(xs[j]-xs[i])))
    zp, fine = z[:], []
    for i, j, c in edges:
        if xs[i] == xs[j]:
            fine.append((i, j, c))
        else:
            t = len(zp)+2
            zp.append((xs[i]+xs[j])/2)
            fine.extend([(i, t, 2*c), (t, j, 2*c)])
    for eta in [0, Q(1, 3), Q("0.9084363133"), Q(999, 1000)]:
        b, j, v = graph(z, edges, eta)
        b1, j1, v1 = graph(zp, fine, eta)
        assert v1 >= v
        for i, k in product(range(len(z)), repeat=2):
            assert b[i][k] == b1[i][k] and j[i][k] == j1[i][k]
    print("Four rational weights and two graphs, all matrix and edge checks passed.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    run()
