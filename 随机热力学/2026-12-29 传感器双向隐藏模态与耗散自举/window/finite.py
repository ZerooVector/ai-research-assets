"""Finite observation bounds. All reported intervals use integer arithmetic."""
from fractions import Fraction as Q
from pathlib import Path
from functools import lru_cache
import csv
import io
import sys
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from count_tilt import I, Data, exact, d, z, s, r, a, b, x0, atanh, pos, view
from count_audit import lni

if not __debug__:
    raise RuntimeError("run without -O")

model = Data(exact("2.4"))
g, h, t, f = model.g, model.h, model.t, model.u
D, J, lam, beta, W = model.D, model.T, model.q-1, model.beta, model.W
length = model.bound
B = (2*h+lam)/(1-beta)
K = 2*h-r+beta*r+lam*B
S = J+lam*(length-1)/t
R0 = (B-1)/K
Ycost = K*((1+length)/f + (length-1)/t)
U = 2*d*(x0+atanh(d/g))
loC = D+J*d*length+lam*length**2/2
hiC = D+z*J**2/2/(1-model.q)
pos(K, S, 1-beta, beta, 1-model.q, loC, D-J*(g-W.sqrt())-loC,
    length-J*d/(1-model.q), hiC-D)


def zero(x):
    assert x.lo <= 0 <= x.hi, view(x, 20)


zero(B-b-f*length)
zero(S-K/W)
zero(K-(B-r)*(1-beta)-lam*(B-1))  # terminal sign at T_f=0


def power(x, k):
    y = I(1)
    while k:
        if k % 2:
            y = y*x
        x = x*x
        k //= 2
    return y


def expi(x):
    # Shrink to |x|<=1/8. The remainder through degree 15 is <10^-26.
    div = 1
    while max(abs(x.lo), abs(x.hi))*8 > I.unit*div:
        div *= 2
    u = x/div
    a = I(1)
    for k in range(15, 0, -1):
        a = 1+a*u/k
    return power(a+I.make(-1, 1), div)


def lnC(x):
    v = (x-1)/(x+1)
    assert max(abs(v.lo), abs(v.hi))*5 <= 2*I.unit
    v2 = v*v
    y = I(0)
    for i in range(27, -1, -1):
        y = I(2)/(2*i+1)+v2*y
    # 2*(2/5)^57/(57*(1-4/25)) < 1e-22
    return v*y+I.make(-1, 1)


def cpow(x, p):
    if p in (1, 2):
        return x**int(p)
    return expi(lnC(x)*p)


def observed(Tf, bt=beta, shift=lam):
    root = (W+2*bt*(g+z)+bt**2*r).sqrt()
    slow = h+shift-root
    fast = h+shift+root
    weight = (1+(g+bt)/root)/2
    y = I(0)
    integ = I(0)
    for rt, c in ((slow, weight), (fast, 1-weight)):
        fac = expi(-rt*Tf)
        y += c*fac
        if rt.lo > 0:
            integ += c*(1-fac)/rt
        else:
            assert rt.hi < 0
            integ += c*(fac-1)/(-rt)
    pos(y)
    return y, integ


@lru_cache(None)
def pocket(tau):
    if not tau:
        return I(1), I(0)
    w = W.sqrt()
    x, y = [(1-expi(-l*tau))/(l*tau) for l in [h-w, h+w]]
    diag, off = (x+y)/2, (x-y)/(2*w)
    pos(diag, off)
    return diag, off


def bursts(k, tau):
    # Propagate the probability divided by (s tau) at each step.
    diag, off = pocket(tau)
    u, v = I(1), I(1)
    for i in range(k-1):
        # (average no-flip propagator) (visible rate matrix) / s
        u, v = (diag*a*v+t*off*b*u)/s, (diag*b*u+f*off*a*v)/s
    out = (a*v+b*u)/(2*s)
    if not tau:
        zero(out-(1/s if k%2 else 1))
    pos(out)
    return out


@lru_cache(None)
def cells(n):
    # Enclose C, C', B-X on each subinterval of the three analytic pieces.
    seq = []
    for i in range(n):
        v = I(Q(i, n), Q(i+1, n))
        l = v*length
        xi = t-2*d*v
        ct = D+J*((xi+W/xi)/2-g)
        oc = D+J*d*l+lam*l**2/2
        for c, dc, gap, width in (
                (ct, J*(W/xi**2-1)/2, B-h+xi, 2*d/n),
                (oc, (J*d+lam*l)/f, B-b-f*l, f*length/n),
                (oc, -(J*d+lam*l)/t, B-a+t*l, t*length/n)):
            c = I.make(max(c.lo, loC.lo), min(c.hi, hiC.hi))
            gap = I.make(max(gap.lo, 0), gap.hi)
            seq.append((lnC(c), dc**2*width, gap))
    return seq


@lru_cache(None)
def energy(p, n):
    a0 = I(0)
    a1 = I(0)
    for logc, sq, gap in cells(n):
        pp = expi(logc*(p-2)) if p != 2 else I(1)
        a0 += pp*sq
        a1 += pp*sq*gap
    return a0*(p/2)**2, a1*(p/2)**2


def cellmax(x, y):
    return I.make(max(x.lo, y.lo), max(x.hi, y.hi))


def bound(k, tau, y, integ, burst, shared, n):
    assert k >= 2 and (shared or k % 2 == 0)
    p = Q(k, k-1) if shared else Q(1)
    hp, lp = cpow(hiC,p), cpow(loC,p)
    if shared:
        alpha = (hiC-loC)/(hp-lp)
        # Both endpoint values coincide.
        zero(alpha*(hp-lp)-hiC+loC)
    else:
        # A preassigned optimizer for the limiting b_k=1 comparison.
        alpha = (I(1)-I(1)/k)*expi((lnC(hiC)-lnC(loC))/k)
        pos(1-alpha)
    delta = cellmax(alpha*hp-hiC, alpha*lp-loC)
    hk = power((1-I(1)/k)/alpha, k-1)/k
    if not shared:
        hk *= hiC
    d0,d1 = energy(p, n)
    # These two upper endpoints define the published certificate.
    D0, D1 = I.make(d0.hi,d0.hi), I.make(d1.hi,d1.hi)
    L = U-K*S*(integ-R0)-Ycost*y
    window = hp+D1+K*D0*y
    A = 1+alpha*tau*hp/2
    result = (L-2*(delta+hk*burst+alpha*tau*window))/A
    return result, dict(p=str(p), alpha=view(alpha), delta=view(delta),
                        hk=view(hk), D0=view(d0), D1=view(d1),
                        gain_b=view(2*hk/A), gain_I=view(K*S/A),
                        gain_Y=view((Ycost+2*alpha*tau*K*D0)/A))


def pair(x):
    return list(view(x, 10))


def rows(n):
    base = {}
    records = []
    obs = {}
    for Tf in (0, 5, 10, 15, 20, 25, 30, 40, 50):
        y, integ = observed(Tf)
        y2, _ = observed(Tf, beta**2, 2*lam)
        obs[str(Tf)] = dict(Y=view(y, 16), I=view(integ, 16), Y2=view(y2, 16),
                            cutoff_only=view(U-K*S*(integ-R0)-Ycost*y, 14))
    Tf = 30
    y, integ = observed(Tf)
    for k in (2, 4, 6, 8, 12, 16, 32, 64, 128, 256, 512, 1024):
        for step in (0, 100, 1000, 5000, 10000, 20000, 50000, 100000):
            tau = Q(step, 10**6)
            burst = bursts(k,tau)
            if tau:
                logP = pair((lni(burst)+lni(s)*k+lni(I(tau))*(k-1))/lni(I(10)))
            else:
                logP = ["",""]
            x, spec = bound(k,tau,y,integ,burst,True,n)
            raw, sp0 = bound(k,tau,y,integ,burst,False,n)
            if tau == Q(1,100):
                base[str(k)] = dict(shared=spec, uniform=sp0)
            inf_time, _ = bound(k,tau,I(0),R0,burst,True,n)
            assert max(x.hi, raw.hi, inf_time.hi) < U.lo
            records.append([k, str(tau), Tf, *pair(burst), *logP,
                            *pair(raw), *pair(x), *pair(inf_time)])
    data = dict(unit=I.unit, subdivisions=n, signal="3/5", rate="12/5",
                U=view(U, 17), Bstar=view(B), K=view(K), S=view(S), J=view(J),
                lambda_=view(lam), beta=view(beta), Ycost=view(Ycost),
                R0=view(R0), m=view(loC), M=view(hiC), end_times=obs,
                order_constants_at_tau_0p01=base)
    return records, data


def main(write):
    records, data = rows(512)
    small, _ = rows(128)
    for p in (Q(1),)+tuple(Q(k,k-1) for k in (2,4,6,8,12,16,32,64,128,256,512,1024)):
        for wide, small_box in zip(energy(p,128),energy(p,512)):
            assert wide.lo < small_box.lo < small_box.hi < wide.hi
    for cur, old in zip(records, small, strict=True):
        assert cur[:7]==old[:7] and all(Q(cur[i])>=Q(old[i]) for i in [7,9,11])
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["k","tau","Tf","b_lo","b_hi","log10P_lo","log10P_hi",
                "uniform_lo","uniform_hi","shared_lo","shared_hi",
                "shared_infinite_time_lo","shared_infinite_time_hi"])
    w.writerows(records)
    for name, content in [("window.csv",f.getvalue()),("window.json",
                          json.dumps(data, indent=2, ensure_ascii=False)+"\n")]:
        path = HERE/name
        if write:
            path.write_text(content, encoding="utf8", newline="\n")
        else:
            assert path.read_text(encoding="utf8")==content, name
    print(len(records), "finite observation rows with two integration meshes")


if __name__=="__main__":
    if sys.argv[1:] not in ([], ["--write"]):
        raise ValueError("optional --write only")
    main(bool(sys.argv[1:]))
