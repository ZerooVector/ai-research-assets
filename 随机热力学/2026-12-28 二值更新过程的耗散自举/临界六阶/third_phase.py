"""A rational third phase on the strict side of the threshold."""
from fractions import Fraction as Q
from pathlib import Path
import sys
import json
from ray import realize, cost, enc
from closed_interval import UNIT
from closed_interval import iv
from onset import original
from currents import L


def build(a, h, y, eps, r):
    w = [(1-y)/2, (1+y)/2]
    mu = [Q(1, 2)-eps*w[0], eps, Q(1, 2)-eps*w[1]]
    alpha = [(1-a)/2-eps*r*w[0], eps*r, (1+a)/2-eps*r*w[1]]
    obj = realize(a, h, [Q(-1), y, Q(1)], mu, alpha)
    # Independent check of S1=-1+az, Sz=-a1-(1+h)z and -mu S=alpha.
    for i in range(3):
        P, N, z = obj["P"], obj["N"], obj["z"]
        row = [Q(0) for _ in z]
        if i>0:
            row[i-1] = N[i-1]
        if i<2:
            row[i+1] = P[i]
        row[i] = -sum(row)-obj["d"][i]
        assert sum(row) == mu[i]*(a*z[i]-1)
        assert sum(x*v for x, v in zip(z, row)) == -mu[i]*(a+(1+h)*z[i])
        assert -row[i]-(P[i-1] if i else 0)-(N[i] if i<2 else 0) == alpha[i]
    return obj


def trial(a, h, j, n, slope):
    ell = Q(1, 2**j)
    eps = Q(1, 2**n)
    y = ell-1
    r = 1-a+slope*ell
    w = build(a, h, y, eps, r)
    ref, alt, gap = cost(a, h, w)
    return w, ref, alt, gap


def point(aa, hh, j, n):
    a, h = Q(aa), Q(hh)
    A, HH = iv(a), iv(h)
    p = 2*A/HH
    b = 2*A/(HH-2*A)
    slope0 = (2*A*L(A)+p*L(p)-b)*(1-A).sq()/2
    slope = Q(slope0.a, UNIT)
    q = original(A, HH)
    w, ref, alt, gap = trial(a, h, j, n, slope)
    assert gap[0]*gap[1]>0 and q.a*q.b>0 and (q.a<0)==(gap[0]>0)
    assert abs(gap[0])>Q(1, 10**70)
    return {"a": aa, "h": hh, "ell_power": j, "epsilon_power": n,
            "slope": str(slope), "F2": enc(*ref, 72), "trial": enc(*alt, 72),
            "gain": enc(*gap, 72), "peak_rate": enc(w["peak"], w["peak"], 5),
            "network": {k: list(map(str, v)) for k, v in w.items() if k!="peak"}}


def compute():
    inputs = (("0.1", "3", 3, 13), ("0.5", "4.3", 6, 12),
              ("0.9", "2", 2, 2), ("0.9", "5.5", 6, 9),
              ("0.9", "5.6", 6, 9),
              ("0.9", "5.5738884572984", 46, 49),
              ("0.9", "5.5738884572985", 46, 49))
    return [point(*t) for t in inputs]


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B third_phase.py [--write]")
    path = Path(__file__).resolve().with_suffix(".json")
    data = compute()
    if sys.argv[1:]:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert json.loads(path.read_bytes()) == data
    print(len(data), "exact three-phase networks, gains", sum(Q(r["gain"][0])>0 for r in data))
