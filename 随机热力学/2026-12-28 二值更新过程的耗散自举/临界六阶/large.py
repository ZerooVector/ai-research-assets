"""Larger spectral witness. The root finder only proposes brackets.
No external dependencies. Run in a separate CPython process.
"""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from pathlib import Path
import json
import sys
import bimodal as b

ROOT = Path(__file__).with_suffix(".json")
Y = """-0.99673690 -0.98548655 -0.96904064 -0.94798560 -0.92258154
-0.89307035 -0.85957687 -0.82216672 -0.78160093 -0.73878306
-0.69028471 -0.63645257 -0.57679965 -0.50948405 -0.43492070
0.43299918 0.50915493 0.57614776 0.63670408 0.69058434
0.73922362 0.78377734 0.82282405 0.85702302 0.88770323
0.91528419 0.93969748 0.96085321 0.97849442 0.99195348""".split()
D0 = """46.28595722 3.56000637 1.04792745 0.46144234 0.24836615
0.15148431 0.10088029 0.07058754 0.05053849 0.03855589
0.03165089 0.02538486 0.02186611 0.01854821 0.01768977
0.01739843 0.01903102 0.02148033 0.02587088 0.03133872
0.04018917 0.05165941 0.06635205 0.08868075 0.12744042
0.19698586 0.33743683 0.67939310 1.81055604 9.23574016""".split()
CUTS = [2,9,13,21,31,46,66,92,124,162,209,264,328,403,490,587,700,825,970,1124,1309,1496,1731,1952,2247,2512,2844,3180,3580,3969,4300]

PREC = 800
SCALE = 10**PREC
ALPHA = "0.000001"


def roots(A, cuts, slow):
    assert len(A) == len(cuts)-1+len(slow)
    assert all(t.hi < b.it(cuts[0]).lo for t in slow)
    diag = [r[i] for i, r in enumerate(A)]
    edge = [A[i-1][i]*A[i][i-1] for i in range(1, len(A))]

    def sign(x):
        t, v = b.it(1), diag[0]-x
        for j in range(1, len(A)):
            t, v = v, (diag[j]-x)*v-edge[j-1]*t
        return v.sign()

    def approx(d, g, x):
        a, r, da, dr = Decimal(1), d[0]-x, Decimal(0), Decimal(-1)
        for j in range(1, len(d)):
            w = d[j]-x
            a, r, da, dr = r, r*w-g[j-1]*a, dr, dr*w-r-g[j-1]*da
        return r, dr

    # Decimal roots are suggestions only. All final brackets are certified
    # afresh on the integer grid, using the full interval matrices.
    out = []
    with localcontext() as ctx:
        ctx.prec = PREC+16

        def midpoint(w):
            return Decimal(w.lo+w.hi)/(2*SCALE)

        d, g = list(map(midpoint, diag)), list(map(midpoint, edge))
        for k, (left, right) in enumerate(zip(cuts, cuts[1:])):
            l, r = Decimal(left), Decimal(right)
            initial = approx(d, g, l)[0] > 0
            for _ in range(42):
                t = (l+r)/2
                if (approx(d, g, t)[0] > 0) == initial:
                    l = t
                else:
                    r = t
            z = (l+r)/2
            for _ in range(8):
                val, derivative = approx(d, g, z)
                z -= val/derivative
            x = int(z*SCALE)
            # Margin also covers cancellations in the continuant.
            rad = 10**64
            assert left*SCALE < x-rad < x+rad < right*SCALE
            assert sign(b.I(x-rad, x-rad))*sign(b.I(x+rad, x+rad)) == -1, k
            out.append(b.I(x-rad, x+rad))
    return out


def logsmall(x):
    r = (x-1)/(x+1)
    assert max(r.hi, -r.lo)*10000 < SCALE
    # Tail <= 2 r^(2K+1)/((2K+1)(1-r^2)).
    K = 102
    assert 3*SCALE < 10000**(2*K+1)
    w, v = r*r, b.it(0)
    for j in range(K-1, -1, -1):
        v = w*v + b.it(2)/(2*j+1)
    return v*r+b.I(-1, 1)


def check():
    b.DIGITS, b.D, b.roots, b.logq = PREC, SCALE, roots, logsmall
    d, x = list(map(b.it, D0)), list(map(b.it, Y))
    modes, leading = b.component(d, x, CUTS)
    print(modes, leading["gain"], flush=True)
    assert Q(leading["gain"][0]) > Q("0.05314373716810096")
    model = b.witness(b.it(ALPHA), d, x, CUTS, modes, h=b.it(3), full=True)
    print("finite", model["gain"], flush=True)
    assert Q(model["gain"][0]) > Q("0.0531")
    return dict(locations=Y, mass_div_a=D0, h=3, a=ALPHA, cuts=CUTS, decimal_grid=PREC,
                leading=leading, finite=model, checked_derivatives=[0, 2*(len(x)+2)])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("Run with no options or --write.")
    data = check()
    if sys.argv[1:]:
        ROOT.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert data == json.loads(ROOT.read_bytes())
