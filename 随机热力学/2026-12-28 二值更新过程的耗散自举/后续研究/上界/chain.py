"""Exact witness for the original q=1/20 clock. Requires Python 3.10+, no solver."""
import csv
from fractions import Fraction as Q
from pathlib import Path
import sys
from hashlib import sha256
from io import StringIO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "复现"))
from upper import read

if not __debug__:
    raise RuntimeError("Rerun without -O. All algebraic tests are mandatory.")

a = Q(19, 21)
SCALE = 10**24
NODES = (1, 2, 4, 8, 16, 32, 64, 128)


def mesh(n, left=Q(8,5), bend=Q(3,2)):
    z, mu, alpha = read("public_witness.json", 90)
    # r is rounded only at the input of the interpolation, prior to repair.
    r = [Q(round(SCALE*p/v), SCALE) for p,v in zip(alpha, mu)]
    if n == 1:
        return z, mu, alpha
    u = [Q(2*j+1-n,2*n) for j in range(n)]

    def interp(vals, factor, k):
        h = [y-x for x,y in zip(vals[:-2], vals[1:-1])]
        h = [(2*h[0]-h[1])*factor] + h + [2*h[-1]-h[-2]]
        for x, b, c in zip(vals[:-1], h, h[1:]):
            for t in u:
                yield x + t*((b+c)/2 + k*t*(c-b))

    x = list(interp(z, left, bend)) + [z[-1]]
    m = [v/n for v in mu[:-1] for _ in u]
    p = [v*w for v,w in zip(m, interp(r, Q(1), Q(1,2)))]
    assert len(x) == len(m)+1 == len(p)+1 == 89*n+1

    def repair(y, target):
        b = (x[-1]-target) / sum((x[-1]-v)*w for v,w in zip(x,y))
        bulk = [v*b for v in y]
        return bulk + [1-sum(bulk)]

    return x, repair(m,0), repair(p,a)


def ceil_div(x,y):
    return -((-x)//y)


def log_series(x):
    """Enclose log(x) * SCALE with integers for 1 <= x <= 2."""
    assert 1 <= x <= 2
    num, den = x.numerator - x.denominator, x.numerator + x.denominator
    # Track SCALE * ((x-1)/(x+1))^(2j+1), with directed division.
    l, h = SCALE*num//den, ceil_div(SCALE*num,den)
    low, high = 0, 0
    for j in range(25):
        low += 2*l//(2*j+1)
        high += ceil_div(2*h,2*j+1)
        if h <= 1:
            # The remaining geometric tail is <= 2*(1/9)/(1-1/9) grid units.
            return low, high+1
        l = l*num*num//(den*den)
        h = ceil_div(h*num*num,den*den)
    # Tail from power 51 onward <= (9/4) * (1/3)^51 / 51.
    assert 9*SCALE < 4*51*3**51
    return low, high+1


L2, H2 = log_series(Q(2))


def entropy(p,q):
    if p < q:
        p, q = q, p
    d, ratio = p-q, p/q
    shift = 0
    while ratio > 2:
        shift += 1
        ratio /= 2
    l,h = log_series(ratio)
    return ((l+shift*L2)*d.numerator//d.denominator,
            ceil_div((h+shift*H2)*d.numerator, d.denominator))


def audit(n):
    x, m, p = mesh(n)
    assert len(m)==len(p)==len(x) and sum(m)==sum(p)==1
    assert min(m)>0 and min(p)>0
    assert sum(v*w for v,w in zip(x,m))==0 and sum(v*w for v,w in zip(x,p))==a
    d = [v*(1-a*y) for v,y in zip(m,x)]
    assert min(d)>0 and sum(d)==1
    # Build by the left recurrence. No edge beyond the last vertex.
    P,N = [],[]
    j = b = Q(0)
    for i,(v,w) in enumerate(zip(x,x[1:])):
        dx = w-v
        assert dx>0
        j += p[i]-d[i]
        b += m[i]*(-2*v-a*(1+v*v))
        P.append(b/dx)
        b -= j*dx
        N.append(b/dx)
    assert min(P)>0 and min(N)>0
    # Verify all sites, including the last, against raw balance and S z.
    for i,v in enumerate(x):
        bal, gen = p[i]-d[i], -v*d[i]
        if i:
            bal += P[i-1]-N[i-1]
            gen += N[i-1]*(x[i-1]-v)
        if i<len(P):
            bal += N[i]-P[i]
            gen += P[i]*(x[i+1]-v)
        assert bal==0 and gen==m[i]*(-a-3*v)
    lo = hi = 0
    for u,v in zip(p+P,d+N):
        l,h = entropy(u,v)
        lo += l
        hi += h
    # Make final enclosure strict by one unit on both sides, then display 15 digits.
    den = 20*SCALE//10**15
    low,high = (7*lo-1)//den, ceil_div(7*hi+1,den)
    assert high-low<=2
    def display(k):
        return f"{k//10**15}.{k%10**15:015}"
    stream = sha256()
    for arr in (x,m,p,d,P,N):
        for item in arr:
            stream.update(f"{item.numerator}/{item.denominator}\n".encode("ascii"))
    return dict(subdivisions=n, states=len(x)+1, edge_pairs=2*len(x)-1,
                lower=display(low), upper=display(high), sha256=stream.hexdigest())


if __name__=="__main__":
    dest = HERE/"bounds.csv"
    f = StringIO()
    for n in NODES:
        row=audit(n)
        if n==1:
            writer=csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
        print(n,row["lower"],row["upper"],flush=True)
    if sys.argv[1:]==["--write"]:
        dest.write_text(f.getvalue(),encoding="utf-8",newline="\n")
    elif len(sys.argv)==1:
        assert f.getvalue()==dest.read_text(encoding="utf-8")
        print("Verified all witnesses and hashes.")
    else:
        raise SystemExit("python -B chain.py [--write]")
