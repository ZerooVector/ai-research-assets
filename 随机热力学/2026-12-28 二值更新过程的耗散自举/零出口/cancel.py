"""Explicit rational cancellation on a machine with a zero cut."""
from pathlib import Path
from sympy import Rational as R, Matrix, eye, zeros
from ranks import loop
from examples import krylov, flux, BASE
import json
import sys

ROOT = Path(__file__).resolve().parent


def test(D, sign):
    S, X, Y = loop(R(1, 8))
    base = krylov(S, X, Y, 12)
    k = 1
    eta = R(1, 10**5)
    # First create a real small residual with exact prescribed fast pole.
    T = S.row_join(zeros(5, 2)).col_join(zeros(2, 5).row_join(-D*eye(2)))
    x = X.col_join(Matrix([eta, eta]))
    y = Y.row_join(Matrix([[sign*eta, -sign*eta]]))
    before = T[:6, :6], x[:6, :], y[:, :6]
    assert krylov(*before, n=12) == [b+sign*eta**2*(-D)**i for i, b in enumerate(base)]
    # Three aggregate/contrast rows with unequal positive aggregate entries.
    O = eye(7)
    H = Matrix([[R(3, 5), R(4, 5), 0],
                [R(12, 25), -R(9, 25), R(4, 5)],
                [R(16, 25), -R(12, 25), -R(3, 5)]])
    for a, i in enumerate([k, 5, 6]):
        for b, j in enumerate([k, 5, 6]):
            O[i, j] = H[a, b]
    assert O*O.T == eye(7)
    physical = O*T*O.T, O*x, y*O.T
    assert krylov(*physical, n=12) == base
    norm, m, flows, mass, cost = flux(*physical)
    norm0, m0, _, _, cost0 = flux(S, X, Y)
    assert norm == norm0 and m == m0 and flows[0, 7] == flows[7, 0] == 0
    assert max(cost[1]-cost0[0], cost0[1]-cost[0]) < 1000*eta**2*BASE
    y[6] *= -1
    wrong = krylov(physical[0], physical[1], y*O.T, 12)
    assert all(wrong[i]-b == 2*sign*eta**2*(-D)**i for i, b in enumerate(base))
    return dict(speed=int(D), residue=str(sign*eta**2), wrong_f0=str(wrong[0]-base[0]),
                old=list(cost0), corrected=list(cost), mass=list(map(str, mass)),
                flow=[[str(x) for x in row] for row in flows.tolist()])


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B cancel.py [--write]")
    rows = [test(R(d), s) for d in [12, 10**3, 10**9, 10**18] for s in [1, -1]]
    value = dict(cost_scale=BASE, eta="1/100000", rows=rows)
    path = ROOT/"cancel.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(value, indent=2)+"\n", encoding="utf8", newline="\n")
    assert value == json.loads(path.read_bytes())
    print(len(rows), "paired cancellations and sign controls verified")


if __name__ == "__main__":
    main()
