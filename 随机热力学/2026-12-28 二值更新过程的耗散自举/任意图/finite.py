"""Rebuild rational two-speed tests on a ring and an extension with circulation."""
from pathlib import Path
from sympy import Rational as R, Matrix, eye, zeros, Poly
from hashlib import sha256
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"树与弦"))
from examples import flux, krylov, BASE

def syl(S, D, A):
    """Solve S U + U D = A. The two-column elimination uses no eigendecomposition."""
    I = eye(S.rows)
    P = S*S+D.trace()*S+D.det()*I
    U = P.inv()*(S*A+A*(D.trace()*eye(2)-D))
    assert S*U+U*D == A
    return U


def input_ring(n, shift):
    assert n in (8, 12)
    S = zeros(n)
    for i in range(n):
        j = (i+1) % n
        S[i, j] = S[j, i] = 1 if i % 2 == 0 else R(4, 5)
        S[i, i] = -3
    if n == 12:
        for i, j in [(4, 5), (5, 8), (8, 4)]:
            S[i, j] += 7
            S[j, i] += 1
            S[i, i] -= 7
            S[j, j] -= 1
    X = Matrix([R(2, 5), R(2, 5), R(16, 5), R(16, 5)]*(n//4))
    Y = Matrix([[R(2, 5), R(2, 5), R(1, 20), R(1, 20)]*(n//4)])
    Y[2] += shift
    Y[6] -= shift
    J = Matrix([[int(i % 4//2 == j) for j in range(2)] for i in range(n)])
    T = Matrix([[-2, R(4, 5)], [R(4, 5), -2]])
    assert S*J == J*T and X == J*Matrix([R(2, 5), R(16, 5)])
    assert Y*J == n*Matrix([[R(1, 5), R(1, 40)]])
    poly = Poly(S.charpoly().as_expr())
    nonreal = n-poly.sqf_part().count_roots()-sum((p-1)*f.count_roots() for f, p in poly.sqf_list()[1])
    assert nonreal == (0 if n == 8 else 2)
    return (S, X, Y), int(nonreal)


def build(n, shift, side, r, xi, eta, scale):
    old, nonreal = input_ring(n, shift)
    S, X, Y = old
    norm, mean, F, mass, cost0 = flux(*old)
    assert norm == n//4 and mean == 1
    I, w = eye(n), eta**2
    i, l, j = 0, 1, 2
    E, Rev = zeros(n), zeros(n)
    E[i, j], Rev[j, i] = 1, 1
    K = E-Rev
    if side == "outer":
        t = R(1, r*r)
        gamma = R(2, 5)
        A = I[:, i].row_join(-t**5*(I[:, j]+I[:, 3]))
        B = Matrix([[t**-4, -gamma], [-gamma, t**-2]])
        tau = zeros(2, 1)
        T = I+w*t**11*(-R(1, 15)*K+xi*E)
        kappa = scale*w*t**11/r
    else:
        s = R(1, r*r)
        u = R(1, 32)
        # 2su / eps = 2u/s^3 has a rational square root.
        A = (I[:, i]+u*I[:, j]).row_join(R(r**3, 4)*(I[:, i]-I[:, j]))
        B = Matrix([[1/s, 0], [0, s**-4]])
        tau = Matrix([-s*u*X[j], 0])
        T = I+w*s*s*u*(-E+R(1, 2)*K)
        kappa = scale*w*s*s/r
    fill = (S+R(6, 5)*I)*(S+R(14, 5)*I)*(I-S).inv()
    assert fill*X == zeros(n, 1)
    St = T*(S+kappa*fill)*T.inv()
    Xt, Yt = T*X, Y*T.inv()
    Z = syl(St.T, B.T, A).T
    D = B+w*Z*A
    U = syl(St, D, A)
    P = I.row_join(-eta*U).col_join((eta*Z).row_join(eye(2)-w*Z*U))
    C = St.row_join(zeros(n, 2)).col_join(zeros(2, n).row_join(-D))
    M = (St-w*A*Z).row_join(eta*A).col_join((eta*A.T).row_join(-B))
    assert M*P == P*C and D.det() > 0 and D.trace() > 0
    x = P*Xt.col_join(eta*tau)
    y = (Yt*(I-w*U*Z)).row_join(eta*Yt*U)
    assert y*P == Yt.row_join(zeros(1, 2))
    O = eye(n+2)
    if side == "outer":
        for a, k in [(l, n), (j, n+1)]:
            O[a, k], O[k, a], O[k, k] = 1, 1, -1
    else:
        # Three orthonormal columns with positive aggregate. Rational, unequal copies.
        # Givens split with last contrast confined to last two rows.
        H = Matrix([[R(3, 5), R(4, 5), 0],
                    [R(12, 25), -R(9, 25), R(4, 5)],
                    [R(16, 25), -R(12, 25), -R(3, 5)]])
        assert H.T*H == eye(3)
        for a, p in enumerate([l, n, n+1]):
            for b, q in enumerate([l, n, n+1]):
                O[p, q] = H[a, b]
    machine = O*M*O.inv(), O*x, y*O.inv()
    M1, x1, y1 = machine
    assert min(x1) > 0 and min(y1) > 0
    for a in range(n+2):
        for b in range(n+2):
            if a != b and M1[a, b] <= 0:
                entry = M1[a, b]
                unit = 10**35
                lower = int(entry.p)*unit//int(entry.q)
                assert lower+1 < 0
                return dict(n=n, shift=str(shift), side=side, r=r, xi=str(xi),
                            eta=str(eta), scale=str(scale), first_failure=[a, b],
                            negative_entry_scale=unit, negative_interval=[lower, lower+1])
    norm1, m1, F1, mass1, cost1 = flux(*machine)
    assert (norm, mean) == (norm1, m1)
    orders = 2*n+2
    assert krylov(*old, n=orders) == krylov(*machine, n=orders)
    gap = [cost0[0]-cost1[1], cost0[1]-cost1[0]]
    # Digest of all normalized occupation and flow fractions in row-major order.
    def hx(x):
        return format(int(x.p), "x")+"/"+format(int(x.q), "x")
    digest = sha256((" ".join(hx(z) for z in mass1+list(F1))+"\n").encode()).hexdigest()
    return dict(n=n, nonreal=nonreal, shift=str(shift), side=side, r=r, xi=str(xi),
                eta=str(eta), scale=str(scale), old_cost=list(cost0), new_cost=list(cost1),
                saving=gap, moments=orders, min_rate_hex=hx(min(M1[a, b] for a in range(n+2)
                         for b in range(n+2) if a != b)), physical_sha256=digest)

def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B finite.py [--write]")
    rows = []
    for n in (8, 12):
        for r in (5, 8):
            for side in ("inner", "outer"):
                for xi in ([R(-1, 60), R(1, 60)] if r == 8 and side == "outer" else [R(0)]):
                    shift = (1 if side == "inner" else -1)*R(1, 32)
                    row = build(n, shift, side, r, xi, R(1, 1000), R(1))
                    if r == 8:
                        assert row["saving"][0] > 0
                        print(n, r, side, xi, row["saving"][0]/BASE, flush=True)
                    else:
                        print(n, r, side, "rejected", row["first_failure"], flush=True)
                    rows.append(row)
    path = ROOT/"finite.json"
    result = dict(cost_scale=BASE, rows=rows)
    if sys.argv[1:]:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")
    assert result == json.loads(path.read_bytes())
    print("6 exact improvements and 4 rejected supports")


if __name__ == "__main__":
    main()
