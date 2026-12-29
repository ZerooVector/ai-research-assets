"""Two measured moments, supporting planes and uniform error bars."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

from verify import inv, prod, mv, log_bounds, pretty, edge_cost


def evaluate(d, g):
    assert 0 < d < 1 and g >= 3
    h, W, Z = 1+g, g*g-d*d, 1-d*d
    c0 = 2*h-Z
    a, b = 1-d, 1+d
    T = [[-h, g+d], [g-d, -h]]
    M = [[0, a], [b, 0]]
    t = mv(M, [1, 1])
    r = t[::-1]
    residual = mv(inv(T), [-1, -1])
    R = sum(residual)/2
    assert R == (2*h-1)/c0 and prod(r, t)/2 == Z
    assert [2*h-c0*u for u in residual] == t
    J = c0/W
    P = h/W
    logs = log_bounds(b*(g+d)/(a*(g-d)))
    cost = [d*q for q in logs]
    observed = [sum(v)*2 for v in zip(edge_cost(b/4, a/4), edge_cost((g+d)/4, (g-d)/4))]
    assert max(cost[0], observed[0]) <= min(cost[1], observed[1])
    D = [1/Z+q/(2*d)-P for q in logs]
    for j in range(2):
        # Test contact at both phases, log terms in one exact expression.
        # Expectation of the affine terms is -U at the reference.
        alpha_beta = ((b/a+a/b)/2-1-P*b-(b-2*h)/(g-d))
        k0 = D[j]*Z-c0/(g-d)+J*b
        assert alpha_beta-2*D[j]+P*Z+D[j]*Z-J+k0 == -cost[j]
    lo = cost[0]-(D[1]+c0*J)*F(1, 10000)
    hi = cost[1]-(D[0]+c0*J)*F(1, 10000)
    return dict(d=str(d), g=str(g), Z=str(Z), R=str(R), U=pretty(*cost, 17),
                D=pretty(*D, 17), c0J=str(c0*J), lower_plane_at_both_plus_1e_4=pretty(lo, hi, 17))


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("Use without -O, optionally pass --write.")
    cases = [(F(3, 5), F(773, 250)), (F(3, 5), F(31, 10)),
             (F(3, 5), F(4)), (F(4, 5), F(7, 2)), (F(9, 10), F(37, 10)),
             (F(999, 1000), F(3828428, 1000000))]
    data = [evaluate(d, g) for d, g in cases]
    path = Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert data == json.loads(path.read_bytes())
    print(len(data), "two-moment planes checked.")


if __name__ == "__main__":
    main()
