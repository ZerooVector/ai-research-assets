"""Rational finite realizations, exact Krylov tests and outward log enclosures."""
from pathlib import Path
from sympy import Rational as R, Matrix, eye, zeros
import json
import sys

ROOT = Path(__file__).resolve().parent
BASE = 10**48
TERMS = 56


def ceil(a, b):
    return -((-a)//b)


def small_log(n, d):
    # 1 <= n/d <= 2.  Use log(x)=2 atanh((x-1)/(x+1)).
    assert 0 < d <= n <= 2*d
    lo, hi = BASE*(n-d)//(n+d), ceil(BASE*(n-d), n+d)
    a, b = lo, hi
    left = right = 0
    for k in range(TERMS):
        left += 2*a//(2*k+1)
        right += ceil(2*b, 2*k+1)
        a, b = a*lo*lo//(BASE**2), ceil(b*hi*hi, BASE**2)
    # 2/(1-1/9) times the first omitted power is safe.
    return left, right+ceil(9*b, 4)


def log_bound(x):
    n, d = (int(k) for k in x.as_numer_denom())
    assert n >= d > 0
    e = n.bit_length()-d.bit_length()
    if d << e > n:
        e -= 1
    i, j = small_log(n, d << e)
    l, h = small_log(2, 1)
    return i+e*l, j+e*h


def entropy(pairs):
    left = right = 0
    for a, b in pairs:
        if a == b:
            continue
        a, b = max(a, b), min(a, b)
        assert b > 0
        l, h = log_bound(a/b)
        n, d = (int(k) for k in (a-b).as_numer_denom())
        left += n*l//d
        right += ceil(n*h, d)
    return left, right


def flux(S, X, Y):
    n = S.rows
    c = -S.inv()*X
    b = -Y*S.inv()
    assert min(c) > 0 and min(b) > 0 and min(X) >= 0 and min(Y) >= 0
    norm = (Y*c)[0]
    m = (b*c)[0]/norm
    assert norm > 0 and m > 0
    F = zeros(n+1)
    for i in range(n):
        F[n, i] = Y[i]*c[i]/norm
        F[i, n] = b[i]*X[i]/norm
        for j in range(n):
            if i != j:
                F[i, j] = b[i]*S[i, j]*c[j]/norm
        assert S[i, i] < 0
    assert min(F) >= 0 and sum(F[n, :]) == 1
    assert all((F[i, j] > 0) == (F[j, i] > 0)
               for i in range(n+1) for j in range(n+1))
    assert F*Matrix([1]*(n+1)) == F.T*Matrix([1]*(n+1))
    pairs = [(F[i, j], F[j, i]) for i in range(n+1) for j in range(i)]
    masses = [b[i]*c[i]/(m*norm) for i in range(n)]
    assert sum(masses) == 1
    return norm, m, F, masses, entropy(pairs)


def krylov(S, X, Y, n=10):
    out = []
    for _ in range(n):
        out.append((Y*X)[0])
        X = S*X
    return out


def original(d):
    S = Matrix([[-5, 2, 0, 0], [2, -R(13, 2), R(3, 2), 0],
                [0, R(3, 2), -R(13, 2), 2], [0, 0, 2, -5]])
    X = Matrix([d, 1, 4, 5-d])
    Y = Matrix([[d, 1, R(1, 2), R(1, 4)+d]])
    assert S.eigenvals() == {x: 1 for x in [-3, -4, -7, -9]}
    assert (Y*Matrix([-1, -R(1, 2), R(1, 2), 1]))[0] == 0
    assert (X.T*Matrix([1, -1, -1, 1]))[0] == 0
    return S, X, Y


def lift(data, s, u, eta, Q, xi):
    S, X, Y = data
    D, w = 1/s, eta**2
    q = eta*s*u
    I = eye(4)
    K = Matrix([[0, 4, 0, 0], [-4, 0, R(3, 2), 0],
                [0, -R(3, 2), 0, 0], [0, 0, 0, 0]])
    assert (K*S-S*K)[1, 3] == 3 > S[2, 3]
    O = (I+q*K/2)*(I-q*K/2).inv()
    assert O*O.T == I
    E = zeros(4)
    E[0, 2] = -1
    E[Q, 2-Q] += xi
    T = (I+w*s*s*u*E)*O
    B = (S+3*I)*(S+9*I)*(I-S).inv()
    kappa = w*(32*s*s*u*u+s**R(5, 2))
    assert kappa.is_Rational
    St, Xt, Yt = T*(S+kappa*B)*T.inv(), T*X, Y*T.inv()
    V = Matrix([1, 0, u, -s*u*S[2, 3]])
    tau = -s*u*X[2]
    W = V.T*(D*I+St).inv()
    d = D+w*(W*V)[0]
    U = (d*I+St).inv()*V
    P = I.row_join(-eta*U).col_join((eta*W).row_join(eye(1)-w*W*U))
    A = (St-w*V*W).row_join(eta*V).col_join((eta*V.T).row_join(Matrix([[-D]])))
    C = St.row_join(zeros(4, 1)).col_join(zeros(1, 4).row_join(Matrix([[-d]])))
    assert A*P == P*C and P.det() == 1 and d > 0
    x = P*Xt.col_join(Matrix([eta*tau]))
    y = Yt.row_join(zeros(1, 1))*P.inv()
    # Same as the orthogonal sum/difference, followed by a positive diagonal gauge.
    R5 = eye(5)
    R5[1, 4], R5[4, 1], R5[4, 4] = 1, 1, -1
    data2 = R5*A*R5.inv(), R5*x, y*R5.inv()
    assert all(a.is_Rational for mat in data2 for a in mat)
    return data2


def record(d, s, u, eta, Q, xi):
    data = original(d)
    data2 = lift(data, s, u, eta, Q, xi)
    mom = krylov(*data)
    assert mom == krylov(*data2)
    assert all(mom[i+2]+12*mom[i+1]+27*mom[i] == 0 for i in range(8))
    norm, m, old, weights, a = flux(*data)
    norm2, m2, new, weights2, b = flux(*data2)
    assert norm == norm2 and m == m2
    L, M = 3*m, 9*m
    a2, h = (L-1)*(M-1), L+M-2
    assert 0 < a2 < 1 and L > 1 and M > L and h*h > 4*a2
    assert min(new[i, j] for i in range(6) for j in range(6) if i != j) > 0
    assert all(z[1]-z[0] <= 10**7 for z in [a, b])
    change = [a[0]-b[1], a[1]-b[0]]
    assert change[0] > 0, [d, s, u, eta, Q, xi, change]
    def convert(mat):
        return [[str(q) for q in row] for row in mat.tolist()]
    return dict(first_cut=str(d), s=str(s), u=str(u), eta=str(eta),
                Q="ij" if Q == 0 else "ji", xi=str(xi),
                normalization=str(norm), mean=str(m), a_squared=str(a2), h=str(h),
                old_mass=list(map(str, weights)), old_flow=convert(old),
                new_mass=list(map(str, weights2)), new_flow=convert(new),
                unscaled_moments=list(map(str, mom)),
                old_cost=list(a), new_cost=list(b), saving=change)


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B examples.py [--write]")
    rows = []
    for d in [R(0), R(1, 8)]:
        for s in [R(1, 400), R(1, 1600)]:
            for Q in [0, 2]:
                for xi in [-R(1, 2), R(1, 2)]:
                    r = record(d, s, R(1, 12), R(1, 20), Q, xi)
                    rows.append(r)
                    print(d, s, Q, xi, r["old_cost"][0]/BASE, r["new_cost"][0]/BASE,
                          r["saving"][0]/BASE)
    result = dict(cost_scale=BASE, log_terms=TERMS, rows=rows)
    path = ROOT/"examples.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")
    assert result == json.loads(path.read_bytes())


if __name__ == "__main__":
    main()
