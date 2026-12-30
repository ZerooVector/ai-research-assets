"""Finite nonzero-drive witnesses on both sides. Integer interval tests only."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"临界六阶"))
import bimodal as b
from nested import threshold
from ray import enc

PREC = 520
GRID = 10**PREC
b.DIGITS, b.D = PREC, GRID
it, dot, zero = b.it, b.dot, b.zero
FILE = HERE/"machines.json"


def logq(x):
    v = (x-1)/(x+1)
    assert 50*max(-v.lo, v.hi) < GRID
    K = 155
    assert 3*GRID < 50**(2*K+1)
    w, t = v*v, it(0)
    for i in range(K-1, -1, -1):
        t = t*w + it(2)/(2*i+1)
    return v*t + b.I(-1, 1)


def roots(matrix, slow):
    """Estimates from Decimal are never accepted without exact separation."""
    n = len(matrix)
    diagonal = [row[i] for i, row in enumerate(matrix)]
    off = [matrix[i][i-1]*matrix[i-1][i] for i in range(1, n)]

    def detsign(t):
        v, w = it(1), diagonal[0]-t
        for j in range(1, n):
            v, w = w, w*(diagonal[j]-t)-off[j-1]*v
        return w.sign()

    def approx(t):
        v, w = Decimal(1), d[0]-t
        dv, dw = Decimal(0), Decimal(-1)
        count = int(w < 0)
        last = w < 0
        for j in range(1, n):
            z = d[j]-t
            v, w, dv, dw = w, z*w-u[j-1]*v, dw, z*dw-w-u[j-1]*dv
            if w:
                count += last != (w < 0)
                last = w < 0
        return count, w, dw

    def mid(z):
        return Decimal(z.lo+z.hi)/(2*GRID)

    out = []
    with localcontext() as ctx:
        ctx.prec = PREC+12
        d, u = list(map(mid, diagonal)), list(map(mid, off))
        for i in range(2, n):
            l, r = Decimal(0), max(d)*4
            for _ in range(115):
                m = (l+r)/2
                if approx(m)[0] <= i:
                    l = m
                else:
                    r = m
            x = (l+r)/2
            for _ in range(8):
                count, value, derivative = approx(x)
                x -= value/derivative
            t = int(x*GRID)
            rad = 10**70
            assert t-rad > (out[-1].hi if out else slow.hi)
            assert detsign(b.I(t-rad, t-rad))*detsign(b.I(t+rad, t+rad)) == -1
            out.append(b.I(t-rad, t+rad))
    assert len(out)+2 == n
    return out


def tuning(a, s, w, Z):
    M = a+s
    v = logq((w+M)/(w-M))
    L = 2*M*w/(w*w-M*M)
    A = w-M
    P = -((s*v+(1+s)*L)/Z+2*a*w/A**2-(v/Z+a/(w+M)+a/A))/2
    B = 1/A**2
    zero(B-((1+s)/Z/A+a/A**2))
    return -P/(2*a*a*B)


def weight(n):
    return (1-Q(1, (2*n+1)**2))/486


def machine(a0, h0, chi0, band, left, right, theta, mode="matched"):
    a, h, chi = map(it, (a0, h0, chi0))
    rows = []
    for n, side, scale in [(left, -1, 1), (right, 1, theta)]:
        for i in range(1, n+1):
            rows.append((side*(1-chi0*Q(3*i,8*(2*n+1))), Q(scale)/(3*i)))
    rows.sort()
    p, z = b.base(a, [it(v) for _,v in rows], [it(v) for v,_ in rows])
    n = len(p)
    g = (h*h-4*a*a).sqrt()
    s = 2*a/(h+g)
    w, Z = 1+a*s, 1-s*s
    zero(w*(w+g)-1-h-a*a)
    zero(2*w+g-2-h)
    zero((w+g-w*s*s)/Z-1-h)
    R = tuning(a, s, w, Z) if mode != "old" else (1+1/h)**2
    conductance = [-g*sum(u*v for u,v in zip(p[:i],z[:i]))/(z[i]-z[i-1])
                   for i in range(1, n)]
    assert min(u.lo for u in conductance) > 0
    L = b.tridiag(p, [it(0)]+conductance+[it(0)])
    for row, v, x in zip(L, b.apply(L, z), z):
        zero(sum(row))
        zero(v-g*x)
    T = [[a*chi*v for v in row] for row in L]
    eig = roots(T, a*chi*g)
    U = [v*v-1 for v in z]
    parts = b.project(T, p, U, eig)
    mixed = [dot(p, u, [x*v for x,v in zip(z,U)]) for u in parts]
    if mode == "symmetric":
        assert theta == 1 and left == right
        # Reflection: U is even and z*U odd. Mixed products vanish exactly.
        for v in mixed:
            zero(v)
        code = "c"*len(parts)
    else:
        assert all(v.sign() != 0 for v in mixed)
        code = "".join("c" if v.sign() < 0 else "b" for v in mixed)
        if mode == "swap":
            code = "".join("b" if k == "c" else "c" for k in code)

    def make(letter, sign):
        return [1+sign*s*x+R*a**3*chi*sum(
            u[i]/root for u, root, k in zip(parts, eig, code) if k == letter)
            for i,x in enumerate(z)]

    f, q = make("b",-1), make("c",1)
    A, B = [[w*x+y for x,y in zip(v,b.apply(L,v))] for v in (f,q)]
    assert all(x.lo > 0 for x in f+q+A+B)
    mu = [p[i]*f[i]*q[i]/Z for i in range(n)]
    alpha = [p[i]*f[i]*B[i]/Z for i in range(n)]
    delta = [p[i]*q[i]*A[i]/Z for i in range(n)]
    P = [u*q[i]*f[i+1]/Z for i,u in enumerate(conductance)]
    N = [u*f[i]*q[i+1]/Z for i,u in enumerate(conductance)]
    for vector in mu, alpha, delta:
        zero(sum(vector)-1)
    S = [[-(L[i][j]+(w if i == j else 0))*f[j]/f[i] for j in range(n)]
         for i in range(n)]
    for i in range(n):
        zero(mu[i]*sum(S[i])+delta[i])
        zero(sum(mu[j]*S[j][i] for j in range(n))+alpha[i])
        if i:
            zero(mu[i-1]*S[i-1][i]-P[i-1])
            zero(mu[i]*S[i][i-1]-N[i-1])
    v = [it(1)]*n
    h1, h2 = it(1), it(-1)
    for j in range(2*n+1):
        zero(sum(x*y for x,y in zip(mu, v))-h1, 18)
        v = b.apply(S, v)
        h1, h2 = h2, -(2+h)*h2-(1+h+a*a)*h1

    def cost(x,y):
        assert x.lo > 0 and y.lo > 0
        return (x-y)*logq(x/y)

    ext = sum(cost(x,y) for x,y in zip(alpha,delta))
    intcost = sum(cost(x,y) for x,y in zip(P,N))
    local = sum((x-y)*logq(u/v) for x,y,u,v in zip(alpha,delta,B,A))
    F = ext+intcost
    zero(local-F)
    F2 = 2*a*logq((1+a)/(1-a))+a*logq((h+2*a)/(h-2*a))
    diff = F2-F
    denom = diff/(a**6*chi**3)
    tight = diff/(a**6*b.I(it(band[0]).lo, it(band[1]).hi)**3)
    assert band[0] > 0
    if mode == "matched":
        assert diff.sign() == 1
    if mode in ("old","swap","symmetric"):
        assert diff.sign() == -1
    return dict(a=str(a0), h=str(h0), spacing=str(chi0), chi_enclosure=enc(*band,n=48),
                left=left, right=right, theta=str(theta), B_states=n,
                mode=mode, grouping=code, scaled_rates=[t.pair(36) for t in eig],
                products=[u.pair(74) for u in mixed], R=R.pair(48),
                external=ext.pair(92), internal=intcost.pair(92),
                baseline=F2.pair(92), cost=F.pair(92), saving=diff.pair(92),
                by_spacing=denom.pair(25), by_true_chi=enc(
                    Q(tight.lo,GRID),Q(tight.hi,GRID),n=23),
                predicted_limit=str(weight(left)+(2*theta-theta*theta)*weight(right))
                  if mode == "matched" else None,
                derivative_orders=[0,2*n],
                flow={key:[t.pair(45) for t in values]
                      for key,values in [("x",z),("p",p),("mu",mu),("alpha",alpha),
                                         ("delta",delta),("P",P),("N",N)]})

def run():
    data = {"grid_digits":PREC,"models":[],"controls":[],"brackets":{}}
    theta = Q(101,100)
    for j in (3,4,5,7,9):
        a = Q(1,10**j)
        lo,hi = threshold(a)
        data["brackets"][str(a)] = list(map(str,(lo,hi)))
        for case in (("tangent","deep") if j<=5 else ("tangent",)):
            h = 3+8*a/3 if case=="tangent" else lo-a**4
            x = (lo-h)/a
            band = x, (hi-h)/a
            for n in (1,2,3,4,5,6,8):
                obs = machine(a,h,x,band,(n+1)//2,n//2,theta)
                ref = Q(obs["predicted_limit"])
                err = max(abs(Q(t)-ref) for t in obs["by_true_chi"])
                gate = err < Q(1,500000) and obs["grouping"].count("b")==n//2
                data["models"].append(dict(case=case,within_2e_6=gate,**obs))
                print(case,j,n,obs["grouping"],obs["by_true_chi"][0],flush=True)
            if case=="deep" and j==4:
                for key,w in (("symmetric",Q(1)),("old",theta),("swap",theta)):
                    bad = machine(a,h,x,band,1,1,w,key)
                    print("control",key,bad["by_true_chi"][0],flush=True)
                    data["controls"].append(bad)
    for n in (1,2,3,4,5,6,8):
        for case in ("deep","tangent"):
            assert any(o["case"]==case and o["B_states"]==n+2 and o["within_2e_6"]
                       for o in data["models"])
    return data


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Run normally or with --write.")
    data = run()
    if sys.argv[1:]:
        FILE.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data == json.loads(FILE.read_bytes())
