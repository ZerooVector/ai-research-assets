"""Attainment threshold, cost intervals, noisy measurements and dual identities."""
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
import sys
import json
from closed_interval import UNIT, iv
from currents import L
from onset import original


def scaled(x):
    s = UNIT//10**16
    lo, hi = x.a//s, -((-x.b)//s)
    assert 0 <= hi-lo <= 2
    return [lo, hi]


def example(astr, hstr):
    a, h = iv(astr), iv(hstr)
    H, S = 1+a, 1-a
    b = 2*a/(h-2*a)
    p = 2*a/h
    ell = p*L(p)
    w = a*L(a)
    C = (2*w+ell-b)/a
    D = C+2/(H*S)
    v = C*H*S/2
    delta = 1-v.sq()-b.sq()*H.sq()/a
    q = original(a, h)
    residual = 4*a.sq()*H.sq()*q-delta
    assert residual.a<=0<=residual.b and residual.b-residual.a<UNIT//10**20
    assert q.a*q.b>0
    row = {"a": astr, "h": hstr, "Q_star": scaled(q), "Delta": scaled(delta),
           "two_phase_optimal": q.a>0, "F2": scaled(4*a*w+2*a*ell)}
    if q.a>0:
        d = (h+a)/a
        c0 = a*(1+d)
        slope = 2*a*b*c0
        f2 = 4*a*w+2*a*ell
        assert H.a>S.b>0 and 2*b.b<UNIT and (2*a-3*b).a>0
        row.update({"L_parameter": scaled(a-1), "H2": scaled(H*S),
                    "laplace_target": scaled(d/c0),
                    "D": scaled(D), "laplace_slope": scaled(slope),
                    "lower_at_errors_1e-4_and_1e-5":
                    scaled(f2-D/10**4-slope/10**5)})
    return row


def spot_checks():
    # Keep log X, log c and log(H/S) independent in the algebraic identities.
    tests = 0
    for a, b, r, t, lX, lc, lh in product(
            (Q(1, 9), Q(4, 5)), (Q(2, 31), Q(1, 3)),
            (Q(0), Q(5, 4)), (Q(0), Q(9, 7)), (Q(0), Q(5, 11)),
            (Q(1, 5), Q(4, 9)), (Q(2), Q(1, 13))):
        H, S, c = 1+a, 1-a, 1+2*b
        d = 3+2/b
        j = b-lc/2
        C = (lh-j)/a
        D = C+2/(H*S)

        def f(s, A, B):
            z = s/b-d
            return A*((a-1)*z-d-a+(z+d)*t)+B*(r-t)-b*r*z+b*H*z

        base = f(2*c, -b/c, lc)
        left = f(c+1, -b, 0)
        assert base == b*(H-r)+2*(1-t)+lc*(r-t)
        assert left-base == 2*j*(r-t)
        for u in (Q(0), Q(1, 17), Q(1, 2), Q(7, 4)):
            FR = f(c*(2+u), b*(u-1)/c, lc+u+u*u/2)
            FL = f(1+c-u, -b*(1+u), -u+u*u/2)
            assert FR-base == 2*b*(H-r)*u+(r+t-2*S)*u*u/2
            assert FL-left == 2*b*(H-t)*u+(r+t-2*S)*u*u/2
            X = 1+u*b
            q = (X+c/X)/2-1
            v = (X-c/X)/2
            inc = (H-r)*(X-c)+(r-t)*(lX-lc)+(H-t)*(c/X-1)
            assert f(c+X, -b/X, lX)-base == inc
            rhs = D*r*t+D*H*S+2*H*(q-b)-(2+C+q-b)*(r+t)-(v-lX+lc/2)*(r-t)
            G0 = -lh*(r-t)-2*a*(r/H-t/S)+D*(r-H)*(t-S)
            assert G0+inc == rhs
            tests += 1

    n = 0
    for a, x, p, v, y in product(
            (Q(1, 7), Q(4, 5)), (Q(1, 100), Q(3, 5), Q(6, 7)),
            (Q(-9, 10), Q(0), Q(1, 5), Q(9, 10)), (Q(1, 6), Q(6, 7)),
            (Q(0), Q(2, 7))):
        H, S, N = 1+a, 1-a, 1+x*x-2*p*x
        r, t = H*(1+x)**2/N, S*(1-x)**2/N
        k = (1-v)/2
        G = (r-t)*4*y-2*a*(r/H-t/S)+2*(1+v)*(r-H)*(t-S)/(H*S)
        assert G*N*N/(16*x*x) == N*((1+a*x/2)*y/x+a/(2*x)*(y/x-1))-(1-k)*(1-p*p)
        assert (r+t-2*S)*N/2 == a*(1+x)**2+2*S*p*x
        assert (r-H)*N == 2*x*H*(1+p)
        n += 1
    return {"independent_symbols_middle_and_both_tails": tests,
            "opposite_rates_normalization": n}


def compute():
    points = (("0.1", "3"), ("0.1", "3.3"), ("0.5", "4"), ("0.5", "4.3"),
              ("0.5", "4.4"), ("0.7", "4.9"), ("0.7", "5"), ("0.9", "5.5"),
              ("0.9", "5.6"), ("0.9", "5.5738884572984"), ("0.9", "5.5738884572985"))
    rows = [example(a, h) for a, h in points]
    assert [x["two_phase_optimal"] for x in rows[-2:]] == [False, True]
    return {"scale": 10**16, "cases": rows, "identity_spot_checks": spot_checks()}


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B attainment.py [--write]")
    path = Path(__file__).resolve().with_suffix(".json")
    data = compute()
    if sys.argv[1:]:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert json.loads(path.read_bytes()) == data
    print(len(data["cases"]), "signed tests.", data["identity_spot_checks"])
