"""Rigorous interval reconstruction from rational input. Standard library only."""
import json
from pathlib import Path
from fractions import Fraction as Q
import sys
from decimal import Decimal, localcontext

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'临界六阶'))
import bimodal as iv
from bimodal import I, it, dot, zero, apply, tridiag

if not __debug__:
    raise RuntimeError("No -O. The assertions are part of this proof.")
DIG = 360
D = 10**DIG
iv.DIGITS, iv.D = DIG,D
a = it(19)/21
gap = 2*(1-a*a).sqrt()
L, M = 2-gap/2, 2+gap/2
s = 2*a/(2+gap)
Z = 1-s*s


def logsmall(x):
    # Terms through degree 189. The tail is below 1e-90.
    assert 2*x.lo >= D and x.hi <= 2*D
    t = (x-1)/(x+1)
    w = t*t
    m = 95
    assert 9*10**90 < 4*(2*m+1)*3**(2*m+1)
    b = it(0)
    for i in reversed(range(m)):
        b = b*w+it(2)/(2*i+1)
    return t*b + I(-D//10**90,D//10**90)


LN2 = logsmall(it(2))


def log(x):
    assert x.lo>0
    k = 0
    while x.hi>2*D:
        k += 1
        x /= 2
    while 2*x.lo<D:
        k -= 1
        x *= 2
    return logsmall(x)+k*LN2


def solve(A, cuts):
    """Laplacian in units of the gap. Two eigenvalues are 0,1 by construction."""
    n = len(A)
    assert len(cuts)==n-1 and it(cuts[0]).lo>D
    diag = [row[i] for i,row in enumerate(A)]
    edge = [A[i-1][i]*A[i][i-1] for i in range(1,n)]

    def sign(t):
        x = I(t,t)
        v,u = it(1),diag[0]-x
        for d,h in zip(diag[1:],edge):
            v,u = u,(d-x)*u-h*v
        return u.sign()

    def guess(t):
        v,u,dv,du = Decimal(1),di[0]-t,Decimal(0),Decimal(-1)
        for d,h in zip(di[1:],ed):
            b = d-t
            v,u,dv,du = u,b*u-h*v,du,b*du-u-h*dv
        return u,du

    eig = []
    with localcontext() as ctx:
        ctx.prec = DIG+16
        di, ed = ([Decimal(v.lo+v.hi)/(2*D) for v in seq] for seq in (diag,edge))
        for ll,rr in zip(cuts,cuts[1:]):
            l,r = Decimal(ll),Decimal(rr)
            sign0 = guess(l)[0]>0
            for _ in range(40):
                t = (l+r)/2
                if (guess(t)[0]>0)==sign0:
                    l = t
                else:
                    r = t
            t = (l+r)/2
            for _ in range(7):
                val,der = guess(t)
                t -= val/der
            pos = int(t*D)
            radius = 10**(DIG-235)
            lower,upper = pos-radius,pos+radius
            assert it(ll).hi<lower<upper<it(rr).lo
            assert sign(lower)*sign(upper)==-1
            eig.append(I(lower,upper))
    return eig


def mode(A, p, root):
    v = [it(1)]
    for i in range(len(p)-1):
        w = (root-A[i][i])*v[i]
        if i:
            w -= A[i][i-1]*v[i-1]
        v.append(w/A[i][i+1])
    norm = dot(p,v,v).sqrt()
    return [t/norm for t in v]


def check(rec,negative=False):
    raw = list(map(Q,rec['mass']))
    n = len(raw)
    assert n>=3 and len(rec['spacing'])==n-1
    assert min(raw)>0 and min(map(Q,rec['spacing']))>0
    p = [v/sum(raw) for v in raw]
    x = [Q(0)]
    for d in rec['spacing']:
        x.append(x[-1]+Q(d))
    mean = dot(p,x,[Q(1)]*n)
    x = [v-mean for v in x]
    norm = it(dot(p,x,x)).sqrt()
    # Normalization cancels in the conductance.
    C = [Q(0)]
    for i in range(n-1):
        C.append(-sum(v*w for v,w in zip(p[:i+1],x[:i+1]))/(x[i+1]-x[i]))
    assert min(C[1:])>0 and sum(p)==1 and sum(v*w for v,w in zip(x,p))==0
    C.append(Q(0))
    p = list(map(it,p))
    C = list(map(it,C))
    x = [it(t)/norm for t in x]
    A = tridiag(p,C)
    lam = [it(0),it(1)]+solve(A, rec['brackets'])
    F = [[it(1)]*n,x]+[mode(A,p,l) for l in lam[2:]]
    for i,(f,l) in enumerate(zip(F,lam)):
        for v,t in zip(apply(A,f),f):
            zero(v-l*t,55)
        # Distinct eigenvectors are orthogonal by self-adjointness. For large
        # chains also check the slow projections, norm and adjacent pair.
        for j in (range(i+1) if n<=16 else sorted({0,min(1,i),max(0,i-1),i})):
            q = F[j]
            zero(dot(p,f,q)-int(i==j),55)
    mask = rec['to_U']
    tilt = it(rec['tilt'])
    assert tilt.lo>0 and len(mask)==len(rec['fast'])==n-2 and set(mask)<={0,1}
    assert all(Q(v)!=0 for v in rec['fast'])
    spec = [L+gap*t for t in lam]
    u = [L,-M*s*tilt]+[it(w)*bit for w,bit in zip(rec['fast'],mask)]
    v = [L,M*s/tilt]+[it(w)*(1-bit) for w,bit in zip(rec['fast'],mask)]

    def synth(c):
        return [sum(x*y for x,y in zip(c,r)) for r in zip(*F)]

    U,V = synth(u),synth(v)
    b,c = (synth([w/l for w,l in zip(coef,spec)]) for coef in (u,v))
    if negative:
        bad = [(s,i,v.pair(25)) for s,y in zip(('U','V','b','c'),(U,V,b,c))
               for i,v in enumerate(y) if v.hi<0]
        if bad:
            return dict(B=n,negative=bad)
    assert min(y.lo for arr in (U,V,b,c) for y in arr)>0
    mu = [pi*bi*ci/Z for pi,bi,ci in zip(p,b,c)]
    alpha = [pi*bi*vi/Z for pi,bi,vi in zip(p,b,V)]
    delta = [pi*ci*ui/Z for pi,ci,ui in zip(p,c,U)]
    P = [gap*C[i+1]*c[i]*b[i+1]/Z for i in range(n-1)]
    N = [gap*C[i+1]*b[i]*c[i+1]/Z for i in range(n-1)]
    for arr in (mu,alpha,delta):
        zero(sum(arr)-1,55)
    for arr in (alpha,delta,P,N):
        assert min(w.lo for w in arr)>0
    for i in range(n):
        res = alpha[i]-delta[i]
        if i:
            res += P[i-1]-N[i-1]
        if i+1<n:
            res += N[i]-P[i]
        zero(res,55)
    zero(sum(x*y/z for x,y,z in zip(alpha,delta,mu))-(1-a*a),55)
    zero(sum(x*y/l/l for x,y,l in zip(u,v,spec))-Z,55)
    # A second check of the transfer, in the physical basis, using the
    # exact two-step recurrence through moment n+1 (Cayley-Hamilton).
    def killed(y):
        out = []
        for i in range(n):
            v = delta[i]*y[i]
            if i:
                v += N[i-1]*(y[i]-y[i-1])
            if i+1<n:
                v += P[i]*(y[i]-y[i+1])
            out.append(v/mu[i])
        return out

    vec = [it(1)]*n
    for l in [L,M]:
        vec = [v-l*t for v,t in zip(killed(vec),vec)]
    bound = 1+max(it(1).hi,max(e.hi for e in spec))//D
    for _ in range(n):
        zero(sum(w*y for w,y in zip(mu,vec)),20)
        vec = [y/bound for y in killed(vec)]
    cut = [(x-y)*log(x/y) for x,y in zip(alpha,delta)]
    arc = [(x-y)*log(x/y) for x,y in zip(P,N)]
    total = sum(cut)+sum(arc)
    direct = sum((x-y)*log(t/q) for x,y,t,q in zip(alpha,delta,V,U))
    zero(total-direct,46)
    E = total*7/20
    rnd = lambda a:[w.pair(25) for w in a]
    return dict(B=n,states=n+1,forward_dimension=2+sum(mask),
                reverse_dimension=n-sum(mask),value=E.pair(30),
                per_visit=total.pair(30),activity=(sum(P)+sum(N)).pair(25),
                equivalent=direct.pair(30),spectrum=rnd(spec),mu=rnd(mu),
                alpha=rnd(alpha),delta=rnd(delta),P=rnd(P),N=rnd(N),
                boundary_entropy=rnd(cut),internal_entropy=rnd(arc))


def run(src, dst, write):
    data = [check(rec) for rec in json.loads((ROOT/src).read_bytes())]
    for r in data:
        print(r['B'],r['value'],r['activity'],flush=True)
    txt = json.dumps(data,indent=2)+'\n'
    if write:
        (ROOT/dst).write_text(txt,encoding='utf8',newline='\n')
    else:
        assert txt==(ROOT/dst).read_text(encoding='utf8')


if __name__=='__main__':
    if sys.argv[1:] not in ([],['--write']):
        raise SystemExit("python -B validation.py [--write]")
    run('proposal.json','small.json',len(sys.argv)>1)
