"""Rational or modular rank certificates for one-component transfer models."""
from pathlib import Path
from math import comb, prod
from fractions import Fraction as Q
from sympy import Rational, Matrix, eye, isprime
import sys
import json

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent/"任意图"), str(ROOT.parent/"树与弦")]
from finite import input_ring
from examples import original, flux, BASE

MOD = 1000003


def chain(n, d):
    S = Matrix(n+1, n+1, lambda i, j: n-i if j == i+1 else i if j == i-1
               else -(1+n) if j == i else 0)
    X = Matrix([prod(range(i-d+1, i+1)) for i in range(n+1)])
    Y = [comb(n, i)*(3*n-2*i) for i in range(n+1)]
    T = list(range((n-d)//2, (n-d)//2+d+1))
    assert min(T) >= d
    prev = Y.copy()
    for k in range(d):
        for j in T:
            Y[j] += Y[k]*prod(Q(k-i, j-i) for i in T if i != j)
        Y[k] = 0
    for e in range(d+1):
        assert sum((v-u)*i**e for i, (u, v) in enumerate(zip(prev, Y))) == 0
    assert min(Y[d:]) > 0
    return S, X, Matrix([Y])


def loop(k):
    S, X, Y = chain(4, 1)
    for i, j, d in [(1, 4, k), (4, 1, k/2)]:
        l = 0 if i == 1 else 3
        c = -d*Rational(j-i, l-i)
        S[i, j] += d
        S[i, l] += c
        S[i, i] -= d+c
    assert S[1, 2]*S[2, 3]*S[3, 4]*S[4, 1] != S[1, 4]*S[4, 3]*S[3, 2]*S[2, 1]
    assert S*X == 4*Matrix([1]*5)-3*X
    return S, X, Y


def moment_law(S, X, Y, L, M):
    n = S.rows
    h = X
    moments = []
    for _ in range(n+2):
        moments.append((Y*h)[0])
        h = S*h
    assert all(moments[j+2]+(L+M)*moments[j+1]+L*M*moments[j] == 0
               for j in range(n))
    slow = (moments[1]+M*moments[0])/(M-L)
    fast = moments[0]-slow
    assert fast < 0 < slow+fast
    norm = slow/L+fast/M
    mean = (slow/L**2+fast/M**2)/norm
    a2 = (L*mean-1)*(M*mean-1)
    assert mean*L > 1 and 0 < a2 < 1 and M <= 4*L
    assert all((X[i] == 0) == (Y[i] == 0) for i in range(n))
    assert min(X) >= 0 and min(Y) >= 0
    assert all(S[i, j] >= 0 and (S[i, j] == 0) == (S[j, i] == 0)
               for i in range(n) for j in range(n) if i != j)
    assert all(S[i, i+1] > 0 for i in range(n-1))
    assert max(S*Matrix([1]*n)) < 0
    return dict(L=str(L*mean), M=str(M*mean), a2=str(a2),
                normalization=str(norm), mean=str(mean), fast_ratio=str(-fast/slow))


def columns(S, X, Y):
    n = S.rows
    return ([("X", i, -1) for i in range(n) if X[i]]
            + [("Y", i, -1) for i in range(n) if Y[i]]
            + [("S", i, j) for i in range(n) for j in range(n) if S[i, j]])


def at_points(S, X, Y, p, labels):
    n = S.rows
    def residue(a):
        return int(a.p)*pow(int(a.q), -1, p) % p
    A = [[residue(S[i, j]) for j in range(n)] for i in range(n)]
    x, y = list(map(residue, X)), list(map(residue, Y))
    for z in range(1, n+3):
        # Solve the primal and transpose systems by independent modular eliminations.
        def solve(T, v):
            P = [[((z if i == j else 0)-a) % p for j, a in enumerate(row)]+[v[i]]
                 for i, row in enumerate(T)]
            for j in range(n):
                u = next(i for i in range(j, n) if P[i][j])
                P[j], P[u] = P[u], P[j]
                a = pow(P[j][j], -1, p)
                P[j] = [b*a % p for b in P[j]]
                for i in range(n):
                    if i != j and P[i][j]:
                        a = P[i][j]
                        P[i] = [(b-a*c) % p for b, c in zip(P[i], P[j])]
            return [row[-1] for row in P]
        a, b = solve(A, x), solve(zip(*A), y)
        yield [b[i] if name == "X" else a[i] if name == "Y"
               else b[i]*a[j] % p for name, i, j in labels]


def pivots(P, p):
    m = len(P)
    A = [row[:] for row in P]
    det = 1
    chosen = []
    for j in range(len(A[0])):
        k = len(chosen)
        u = next((i for i in range(k, m) if A[i][j]), None)
        if u is None:
            continue
        if u != k:
            det *= -1
            A[k], A[u] = A[u], A[k]
        det = det*A[k][j] % p
        scale = pow(A[k][j], -1, p)
        for i in range(k+1, m):
            a = scale*A[i][j]
            A[i] = [(b-a*c) % p for b, c in zip(A[i], A[k])]
        chosen.append(j)
        if k+1 == m:
            break
    return chosen, det if len(chosen) == m else None


def check(data, L, M, d, name):
    S, X, Y = data
    n = S.rows
    law = moment_law(S, X, Y, L, M)
    labels = columns(S, X, Y)
    P = list(at_points(S, X, Y, MOD, labels))
    chosen, det = pivots(P, MOD)
    rank = len(chosen)
    if rank < n+2 or n <= 12:
        exact = []
        for z in range(1, n+3):
            R = (z*eye(n)-S).inv()
            a, b = R*X, Y*R
            exact.append([b[i] if key == "X" else a[i] if key == "Y" else b[i]*a[j]
                          for key, i, j in labels])
        assert Matrix(exact).to_DM().rank() == rank
    assert rank-1 >= max(3, d+2)
    assert (rank < n+2) == (name == "ring8")
    if name.startswith("depth"):
        assert Rational(law["fast_ratio"]) == Rational(d, 2*(n-1))
        cut_count = sum(i[0] != "S" for i in labels)
        assert len(pivots([a[:cut_count] for a in P], MOD)[0]) == n
    return dict(name=name, phases=n, depth=d, columns=len(labels), law=law, unpinned=rank,
                pinned=rank-1, target=n+1, full=rank == n+2, selected=chosen,
                determinant_modulo=det, input_x=list(map(str, X)), input_y=list(map(str, Y)))


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B ranks.py [--write]")
    assert isprime(MOD)
    rows = []
    for d, n in enumerate([4, 9, 18, 25, 34, 43, 51], 1):
        rows.append(check(chain(n, d), Rational(1), Rational(3), d, "depth"+str(d)))
    for d in [0, Rational(1, 8)]:
        rows.append(check(original(d), Rational(3), Rational(9), int(not d), "chain4_"+str(d)))
    for n in [8, 12]:
        rows.append(check(input_ring(n, Rational(1, 32))[0],
                          Rational(6, 5), Rational(14, 5), 0, "ring"+str(n)))
    loops = []
    for k in [Rational(1, 8), Rational(1, 12)]:
        model = loop(k)
        row = check(model, Rational(1), Rational(3), 1, "loop_"+str(k))
        norm, mean, F, mass, interval = flux(*model)
        row.update(S=[[str(x) for x in r] for r in model[0].tolist()],
                   cost=list(interval), masses=list(map(str, mass)),
                   flows=[[str(x) for x in r] for r in F.tolist()])
        rows.append(row)
        loops.append(row)
    assert loops[0]["law"] == loops[1]["law"]
    assert loops[0]["cost"][0]-loops[1]["cost"][1] > 4128*BASE//100000
    result = dict(prime=MOD, rows=rows, cost_scale=BASE)
    path = ROOT/"ranks.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")
    assert result == json.loads(path.read_bytes())
    for row in rows:
        print(row["name"], row["pinned"], row["target"], row["determinant_modulo"])


if __name__ == "__main__":
    main()
