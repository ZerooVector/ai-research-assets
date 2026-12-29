"""Activity thresholds from the split spectral test. Run check.py first."""
from fractions import Fraction as Q
from pathlib import Path
from math import isqrt
import csv
import io
import sys

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
HERE = Path(__file__).resolve().parent
F = Q(7,20)
a = Q(19,21)
h = 1-Q(isqrt((1-a*a)*10**36//1)+1,10**18)
assert (1-h)**2>1-a*a and 0<h<1


def phi(x):
    # Positive 64-term lower polynomial for 2 z atanh z, z^2=x(2-x).
    assert 0<x<1
    v = x*(2-x)
    u = 0
    for j in reversed(range(64)):
        u = v*(u+Q(2,2*j+1))
    return u


def main():
    with (HERE/'certified.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    opts = [(Q(t['base']),Q(t['bound']),t['file']) for t in rows]
    # Original analytic boundary inequality and the full internal activity term.
    boundary = 4*a*sum(a**(2*j+1)/(2*j+1) for j in range(240))
    opts.append((4,F*(boundary+4*h),"analytic"))
    buf = io.StringIO()
    out = csv.writer(buf,lineterminator="\n")
    out.writerow(["mean_B_jumps_cap","exit_cap_original","analytic_floor_12",
                  "best_floor_12","certificate"])
    for jumps in map(Q,("1","2","3","3.37467","3.50","3.69","3.696","3.69619",
                        "4","5","8","10","15","20","40","100","200")):
        gain = F*(jumps*phi(h/jumps)/4-h)
        assert gain>0
        candidates = [(c+b*gain,name) for b,c,name in opts]
        best,name = max(candidates)
        out.writerow([str(jumps),str(Q(21,40)*(1+jumps)),candidates[-1][0]*10**12//1,
                      best*10**12//1,name])
        if jumps==Q("3.69619"):
            assert best>Q("2.727406712316")>candidates[-1][0]
            assert name=="split3.65_fine_quad_plain_640_5.json"
    path = HERE/'activity.csv'
    if '--write' in sys.argv:
        path.write_text(buf.getvalue(),encoding="utf8",newline="\n")
    assert buf.getvalue()==path.read_text(encoding="utf8")
    print(buf.getvalue(),end="")


if __name__=="__main__":
    main()
