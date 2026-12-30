"""Two-sided hidden modes. Independent of any floating point search.
All interval endpoints are integers in units of 10**(-DIGITS).
"""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import json
import sys

DIGITS = 160
D = 10**DIGITS
FILE = Path(__file__).with_suffix(".json")


def fmt(t, n):
    a, b = divmod(abs(t), 10**n)
    return ("-" if t < 0 else "") + str(a) + "." + str(b).zfill(n)


class I:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        assert lo <= hi
        self.lo, self.hi = lo, hi

    def __neg__(s):
        return I(-s.hi, -s.lo)

    def __add__(s, o):
        t = it(o)
        return I(s.lo + t.lo, s.hi + t.hi)

    __radd__ = __add__

    def __sub__(s, o):
        return s + (-it(o))

    def __rsub__(s, o):
        return it(o) + (-s)

    def __mul__(s, o):
        t = it(o)
        w = s.lo*t.lo, s.lo*t.hi, s.hi*t.lo, s.hi*t.hi
        return I(min(w)//D, -(-max(w)//D))

    __rmul__ = __mul__

    def __truediv__(s, o):
        t = it(o)
        if t.hi < 0:
            return -s / (-t)
        assert t.lo > 0
        w = (s.lo*D//t.lo, s.lo*D//t.hi)
        v = (-s.hi*D//t.lo, -s.hi*D//t.hi)
        return I(min(w), -min(v))

    def __rtruediv__(s, o):
        return it(o)/s

    def __pow__(s, n):
        assert n >= 0 and isinstance(n, int)
        w = it(1)
        for _ in range(n):
            w = w*s
        return w

    def sqrt(s):
        assert s.lo >= 0
        return I(isqrt(s.lo*D), isqrt(s.hi*D) + 1)

    def pair(s, n=26):
        d = 10**(DIGITS-n)
        assert s.hi-s.lo < d, (s.hi-s.lo, n)
        return [fmt(s.lo//d, n), fmt(-(-s.hi//d), n)]

    def sign(s):
        return int(s.lo > 0) - int(s.hi < 0)


def it(x):
    if isinstance(x, I):
        return x
    assert isinstance(x, (Q, int, str))
    f = Q(x)*D
    return I(f.numerator//f.denominator, -(-f.numerator//f.denominator))


def zero(s, n=70):
    assert s.lo <= 0 <= s.hi and s.hi-s.lo < 10**(DIGITS-n)


def logq(x):
    assert 2*x.lo >= D and x.hi <= 2*D
    r = (x-1)/(x+1)
    w = r*r
    # |r| <= 1/3. Tail after K=170 terms < 1 grid unit.
    K = 170
    assert 9*D < 4*(2*K+1)*3**(2*K+1)
    y = it(0)
    for j in range(K-1, -1, -1):
        y = w*y + it(2)/(2*j+1)
    return r*y+I(-1, 1)


def cost(f, g):
    assert f.lo > 0 and g.lo > 0
    return (f-g)*logq(f/g)


def dot(p, y, z):
    assert len(p) == len(y) == len(z)
    return sum(w*u*v for w, u, v in zip(p, y, z))


def apply(A, v):
    assert len(A) == len(v)
    return [sum(w*t for w, t in zip(r, v) if w.lo or w.hi) for r in A]


def tridiag(p, C):
    n = len(p)
    assert len(C) == n+1
    A = [[it(0) for _ in p] for _ in p]
    for i in range(n):
        A[i][i] = (C[i]+C[i+1])/p[i]
        if i:
            A[i][i-1] = -C[i]/p[i]
        if i+1 < n:
            A[i][i+1] = -C[i+1]/p[i]
    return A


def roots(A, cuts, slow):
    """One sign change per interval, plus the known roots in slow."""
    assert len(A) == len(cuts)-1+len(slow)
    assert all(t.hi < it(cuts[0]).lo for t in slow)
    d = [r[i] for i, r in enumerate(A)]
    b = [A[i-1][i]*A[i][i-1] for i in range(len(A)) if i]

    def sign(u):
        x = I(u, u)
        v, w = it(1), d[0]-x
        for j in range(1, len(A)):
            v, w = w, (d[j]-x)*w-b[j-1]*v
        return w.sign()

    result = []
    for x, y in zip(cuts, cuts[1:]):
        l, r = it(x).lo, it(y).lo
        start = sign(l)
        assert l < r and start*sign(r) == -1
        while r-l > 10**(DIGITS-130):
            m = (l+r)//2
            sg = sign(m)
            if not sg:
                l1, r1 = m-10**(DIGITS-132), m+10**(DIGITS-132)
                assert l <= l1 < r1 <= r and sign(l1) == start == -sign(r1)
                l, r = l1, r1
                break
            if sg == start:
                l = m
            else:
                r = m
        assert sign(l)*sign(r) == -1
        result.append(I(l, r))
    return result


def project(A, p, z, eig):
    # z lies in the space spanned by precisely the specified eigenvalues.
    parts = []
    for i, t in enumerate(eig):
        v = z[:]
        for j, u in enumerate(eig):
            if j != i:
                v = [(w-u*x)/(t-u) for w, x in zip(apply(A, v), v)]
        for a, b in zip(apply(A, v), v):
            zero(a-t*b)
        for w in parts:
            zero(dot(p, v, w))
        parts.append(v)
    for u, q in zip(z, zip(*parts)):
        zero(sum(q)-u)
    return parts


def component(p, y, cuts):
    grid = [-1]+y+[1]
    edge = [it(3)/(2*(v-u)) for u, v in zip(grid, grid[1:])]
    A = tridiag(p, edge)
    u = [1-t*t for t in y]
    yu = [s*t for s, t in zip(y, u)]
    ev = roots(A, cuts, [])
    parts = project(A, p, u, ev)
    mix = [dot(p, v, yu) for v in parts]
    assert all(t.sign() for t in mix)
    shape = "".join("b" if t.sign() > 0 else "c" for t in mix)
    tau0 = it(512)/729 * sum(t*t.sign() for t in mix)
    quad = it(256)/81 * sum(dot(p, v, u)/e for e, v in zip(ev, parts))
    # Second computation of the loss via the Green kernel.
    loss = it(0)
    for i in range(len(p)):
        for j in range(len(p)):
            g = (1+y[min(i, j)])*(1-y[max(i, j)])/3
            loss += (p[i]*u[i])*(p[j]*u[j])*g
    zero(quad-loss*256/81)
    assert (tau0-quad-Q(376, 10935)).lo > 0
    return shape, {"spectrum": [z.pair() for z in ev],
                   "signed_products": [z.pair() for z in mix],
                   "linear": tau0.pair(), "penalty": quad.pair(),
                   "gain": (tau0-quad).pair(),
                   "best_scale": (tau0/(2*quad)).pair(),
                   "rescaled_gain": (tau0*tau0/(4*quad)).pair()}


def base(a, c, y):
    # Residual two-atom law with moments 0,1,0 at positive orders 1,2,3
    # after adding the prescribed internal atoms.
    w = [a*t for t in c]
    R = 1-sum(w)
    m, u, v = [(target-sum(q*t**j for q, t in zip(w, y)))/R
               for j, target in enumerate((0, 1, 0), 1)]
    T = (v-m*u)/(u-m*m)
    W = (T*T+4*(u-m*T)).sqrt()
    l, r = (T-W)/2, (T+W)/2
    x = [l]+y+[r]
    p = [R*(r-m)/W]+w+[R*(m-l)/W]
    assert all(t.lo > 0 for t in p)
    assert all(t.hi < u.lo for t, u in zip(x, x[1:]))
    for j, target in enumerate((1, 0, 1, 0)):
        zero(sum(q*t**j for q, t in zip(p, x))-target)
    return p, x

def witness(a, mass, y, cuts, code, h=it(3), prefactor=None, full=False):
    p, x = base(a, mass, y)
    g = (h*h-4*a*a).sqrt()
    s = 2*a/(h+g)
    w = 1+a*s
    Z = 1-s*s
    zero(s*g-a*Z)
    zero(w*(w+g)-1-h-a*a)
    zero(2*w+g-2-h)
    zero((w+g-w*s*s)/Z-1-h)
    C = [-g*sum(t*u for t, u in zip(p[:i], x[:i]))/(x[i]-x[i-1])
         for i in range(1, len(p))]
    assert all(t.lo > 0 for t in C)
    L = tridiag(p, [it(0)]+C+[it(0)])
    for row, t, u in zip(L, apply(L, x), x):
        zero(sum(row))
        zero(t-g*u)
    A = [[a*t for t in row] for row in L]
    u = [t*t-1 for t in x]
    eig = roots(A, cuts, [it(0), a*g])
    parts = project(A, p, u, eig)
    assert len(eig) == len(code)
    assert all(dot(p, z, z).lo > 0 for z in parts)
    factor = (1+1/h)**2 if prefactor is None else prefactor

    def make(letter, sigma):
        return [1+sigma*s*t + factor*a**3*sum(
                z[i]/e for j, (z, e) in enumerate(zip(parts, eig)) if code[j] == letter)
                for i, t in enumerate(x)]

    b, c = make("b", -1), make("c", 1)
    Ab, Ac = [[w*f+t for t, f in zip(apply(L, d), d)] for d in (b, c)]
    assert all(z.lo > 0 for z in Ab+Ac+b+c)
    n = len(p)
    mu = [p[i]*b[i]*c[i]/Z for i in range(n)]
    alpha = [p[i]*b[i]*Ac[i]/Z for i in range(n)]
    delta = [p[i]*c[i]*Ab[i]/Z for i in range(n)]
    P = [C[i]*c[i]*b[i+1]/Z for i in range(n-1)]
    N = [C[i]*b[i]*c[i+1]/Z for i in range(n-1)]
    for row in mu, alpha, delta:
        zero(sum(row)-1)
    # Rebuild S and check moments against the recurrence of the transform
    # through twice the order of S, separately from the spectral proof.
    S = [[-(L[i][j]+(w if i == j else 0))*b[j]/b[i]
          for j in range(n)] for i in range(n)]
    for i in range(n):
        zero(mu[i]*sum(S[i])+delta[i])
        zero(sum(mu[j]*S[j][i] for j in range(n))+alpha[i])
        if i:
            zero(mu[i-1]*S[i-1][i]-P[i-1])
            zero(mu[i]*S[i][i-1]-N[i-1])
    z = [it(1)]*n
    h0, h1 = it(1), it(-1)
    for j in range(2*n+1):
        res = sum(t*f for t, f in zip(mu, z))-h0
        if not (res.lo <= 0 <= res.hi and res.hi-res.lo < 10**(DIGITS-18)):
            raise ArithmeticError(("unresolved derivative", j, res.lo, res.hi, DIGITS))
        zero(res, 18)
        z = apply(S, z)
        h0, h1 = h1, -(2+h)*h1-(1+h+a*a)*h0
    ext = sum(cost(x1, x2) for x1, x2 in zip(alpha, delta))
    internal = sum(cost(x1, x2) for x1, x2 in zip(P, N))
    local = sum((v-t)*logq(y/z) for v, t, y, z in zip(alpha, delta, Ac, Ab))
    F = ext+internal
    zero(local-F)
    F2 = 2*a*logq((1+a)/(1-a))+a*logq((h+2*a)/(h-2*a))
    saving = (F2-F)/a**6
    d = {"modes": code, "scaled_fast_rates": [e.pair() for e in eig],
         "external": ext.pair(76), "internal": internal.pair(76),
         "baseline": F2.pair(76), "cost": F.pair(76), "gain": saving.pair(25)}
    if full:
        d["generator_input"] = {k: [t.pair(38) for t in row]
                                for k, row in (("x", x), ("p", p), ("mu", mu),
                                               ("alpha", alpha), ("delta", delta),
                                               ("P", P), ("N", N))}
    return d


SAMPLES = {
    "radical": (["-2/3", "5/6"], ["1/4", "1"], [2, 14, 31]),
    "four": (["-0.65869", "0.83086"], ["0.2386", "0.9357"], [2, 15, 30]),
    "six": (["-0.933", "-0.663", "0.6", "0.855"],
            ["2.3", "0.2", "0.133", "0.5"], [2, 13, 25, 53, 95]),
}


def series(name, ys, cs, cuts):
    y, c = list(map(it, ys)), list(map(it, cs))
    code, theory = component(c, y, cuts)
    if name == "radical":
        exact = (5000*it(10).sqrt()-8204)/177147
        assert exact.pair() == theory["gain"]
        assert code == "bc"
    out = {"locations": ys, "mass_div_a": cs, "root_cuts": cuts,
           "leading": theory, "finite": {}}
    for j in (2, 3, 4, 6, 9):
        a = it(1)/(10**j)
        obs = witness(a, c, y, cuts, code, full=j == 3)
        assert Q(obs["gain"][0]) > Q(376, 10935) or j < 3
        if j == 9:
            assert abs(Q(obs["gain"][0])-Q(theory["gain"][0])) < Q(1, 10**7)
        out["finite"]["1e-"+str(j)] = obs
    if name == "radical":
        a = it("0.001")
        out["controls"] = {t: witness(a, c, y, cuts, t) for t in ("cb", "bb", "cc")}
        out["controls"]["incorrect_factor_10_over_9"] = witness(
            a, c, y, cuts, code, prefactor=it(10)/9)
        assert all(Q(r["gain"][1]) < 0 for r in out["controls"].values())
    return out


def main():
    assert __debug__ and sys.argv[1:] in ([], ["--write"])
    data = {"decimal_grid": DIGITS,
            "models": {k: series(k, *args) for k, args in SAMPLES.items()}}
    if sys.argv[1:]:
        FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n",
                        encoding="utf-8", newline="\n")
    assert data == json.loads(FILE.read_bytes())
    for k, v in data["models"].items():
        print(k, "limit", v["leading"]["gain"])
        for a, r in v["finite"].items():
            print(a, r["gain"])
        for a, r in v.get("controls", {}).items():
            print(a, r["gain"])


if __name__ == "__main__":
    main()
