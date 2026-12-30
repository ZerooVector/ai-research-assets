"""Two-sided elimination for large Jacobi witnesses. Standard library only."""
import json
import sys
from pathlib import Path
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import isqrt

if not __debug__:
    raise RuntimeError("Assertions required.")
digits = 120
D = 10**digits


class I:
    """Closed interval of grid points. Constructor expects scaled integers."""
    __slots__ = ('lo','hi')

    def __init__(self, l, h):
        assert l<=h
        self.lo,self.hi = l,h

    def __neg__(x):
        return I(-x.hi,-x.lo)

    def __add__(x,y):
        if isinstance(y,int):
            return I(x.lo+y*D,x.hi+y*D)
        return I(x.lo+y.lo,x.hi+y.hi)

    __radd__ = __add__

    def __sub__(x,y):
        if isinstance(y,int):
            return I(x.lo-y*D,x.hi-y*D)
        return I(x.lo-y.hi,x.hi-y.lo)

    def __rsub__(x,y):
        return -x+y

    def __mul__(x,y):
        if isinstance(y,int):
            if y<0:
                return (-x)*(-y)
            return I(x.lo*y,x.hi*y)
        a,b,c,d = x.lo,x.hi,y.lo,y.hi
        if a>=0:
            l,h = (a*c if c>=0 else b*c),(b*d if d>=0 else a*d)
        elif b<=0:
            l,h = (a*d if d>=0 else b*d),(b*c if c>=0 else a*c)
        else:
            l,h = min(a*d,b*c),max(a*c,b*d)
        return I(l//D,-(-h//D))

    __rmul__ = __mul__

    def __truediv__(x,y):
        if isinstance(y,int):
            assert y>0
            return I(x.lo//y,-(-x.hi//y))
        if y.hi<0:
            return (-x)/(-y)
        assert y.lo>0
        return I((x.lo*D)//(y.hi if x.lo>=0 else y.lo),
                 -((-x.hi*D)//(y.lo if x.hi>=0 else y.hi)))

    def sqrt(x):
        assert x.lo>=0
        return I(isqrt(x.lo*D),isqrt(x.hi*D)+1)

    def pair(x,n=22):
        assert x.hi-x.lo<10**(digits-n)
        def fmt(i):
            u,v = divmod(abs(i),10**n)
            return ('-' if i<0 else '')+str(u)+'.'+str(v).zfill(n)
        y = 10**(digits-n)
        return [fmt(x.lo//y),fmt(-(-x.hi//y))]


def iv(q):
    v = Q(q)*D
    return I(v//1,-(-v//1))


def zero(x,places=43):
    assert x.lo<=0<=x.hi and x.hi-x.lo<10**(digits-places)


def logsmall(x):
    assert 2*x.lo>=D and x.hi<=2*D
    z = (x-1)/(x+1)
    w = z*z
    b = iv(0)
    for c in coefs:
        b = b*w+c
    # K=75. Absolute remainder <= 9/(4*151*3^151).
    assert 9*10**70<4*151*3**151
    return z*b+I(-10**(digits-70),10**(digits-70))


coefs = [iv(Q(2,j)) for j in range(149,0,-2)]
LN2 = logsmall(iv(2))


def log(x):
    assert x.lo>0
    k = x.hi.bit_length()-D.bit_length()
    x = x/(2**k) if k>=0 else x*2**(-k)
    if x.hi>2*D:
        x = x/2
        k += 1
    if x.lo*2<D:
        x = x*2
        k -= 1
    return logsmall(x)+k*LN2


def vecsum(q):
    return sum(q,iv(0))


def rational(rec):
    p = list(map(Q,rec['mass']))
    n = len(p)
    assert min(p)>0 and len(rec['spacing'])==n-1
    total = sum(p)
    p = [v/total for v in p]
    x = [Q(0)]
    for h in map(Q,rec['spacing']):
        assert h>0
        x.append(x[-1]+h)
    mean = sum(y*z for y,z in zip(p,x))
    x = [z-mean for z in x]
    assert sum(u*v for u,v in zip(p,x))==0
    norm = iv(sum(t*z*z for t,z in zip(p,x))).sqrt()
    C = [Q(0)]
    y = Q(0)
    for i in range(n-1):
        y += p[i]*x[i]
        assert y<0
        C.append(-y/(x[i+1]-x[i]))
    C.append(Q(0))
    lo = [iv(c/z) for c,z in zip(C,p)]
    hi = [iv(c/z) for c,z in zip(C[1:],p)]
    return list(map(iv,p)),[iv(z)/norm for z in x],list(map(iv,C)),lo,hi


class Pivot:
    def __init__(self,lo,hi):
        self.lo,self.hi = lo,hi
        self.d = [u+v for u,v in zip(lo,hi)]
        self.n = len(lo)
        self.edge = [u*v for u,v in zip(hi,lo[1:])]
        def approx(t):
            return Decimal(t.lo+t.hi)/(2*D)
        self.di = list(map(approx,self.d))
        self.e = list(map(approx,self.edge))

    def suggest(self,c,j):
        d,e = self.di,self.e
        t = Decimal(c)
        for _ in range(5):
            # Newton step for the continuant via Schur complements.
            y,dy = d[0]-t,Decimal(-1)
            for i in range(1,j+1):
                dy,y = -1+e[i-1]*dy/(y*y),d[i]-t-e[i-1]/y
            if j+1<len(d):
                z,dz = d[-1]-t,Decimal(-1)
                for i in range(len(d)-2,j,-1):
                    dz,z = -1+e[i]*dz/(z*z),d[i]-t-e[i]/z
                dy,y = dy+e[j]*dz/(z*z),y-e[j]/z
            t -= y/dy
        return int(t*D)

    def residual(self,t,j,mode=False):
        d,h,l = self.d,self.hi,self.lo
        n = self.n
        y = d[0]-t
        vec = [None]*n if mode else None
        for i in range(j):
            r = h[i]/y
            if mode:
                vec[i] = r
            y = d[i+1]-t-l[i+1]*r
        if j+1<n:
            z = d[-1]-t
            for i in range(n-1,j,-1):
                r = l[i]/z
                if mode:
                    vec[i] = r
                if i>j+1:
                    z = d[i-1]-t-h[i-1]*r
            y = y-h[j]*r
        if mode:
            vec[j] = iv(1)
            for i in reversed(range(j)):
                vec[i] = vec[i]*vec[i+1]
            for i in range(j+1,n):
                vec[i] = vec[i]*vec[i-1]
        return y,vec

    def check(self,rec,p,i):
        j = rec['pivot'][i]
        assert 0<=j<self.n and rec['sign'][i] in [-1,1]
        t = self.suggest(rec['centres'][i],j)
        radius = 10**(digits-84)
        left,right = t-radius,t+radius
        assert D<iv(rec['brackets'][i]).lo<=iv(rec['brackets'][i]).hi<left<right<iv(rec['brackets'][i+1]).lo
        a = self.residual(I(left,left),j)[0]
        b = self.residual(I(right,right),j)[0]
        assert a.lo>0>b.hi
        # The full interval check ensures no pole between the endpoints.
        loc = I(left,right)
        y,f = self.residual(loc,j,True)
        zero(y)
        norm = vecsum(w*z*z for w,z in zip(p,f)).sqrt()
        v = [rec['sign'][i]*w/norm for w in f]
        zero(vecsum(w*z*z for w,z in zip(p,v))-1)
        # The sign is part of the definition. Avoid using a tiny end entry.
        return loc,v


def check(rec):
    p,x,C,lo,hi = rational(rec)
    n = len(p)
    a = iv(19)/21
    gap = 2*(1-a*a).sqrt()
    L,M = 2-gap/2,2+gap/2
    s = 2*a/(2+gap)
    Z = 1-s*s
    theta = iv(rec['tilt'])
    assert n>=3 and theta.lo>0 and len(rec['brackets'])==n-1
    for name in ['sign','pivot','centres','fast','to_U']:
        assert len(rec[name])==n-2
    assert set(rec['to_U'])<={0,1}
    b = [1-s*theta*q for q in x]
    c = [1+s*q/theta for q in x]
    U = [L-M*s*theta*q for q in x]
    V = [L+M*s*q/theta for q in x]
    spec = [L,M]
    with localcontext() as ctx:
        ctx.prec = digits+4
        piv = Pivot(lo,hi)
        for i in range(n-2):
            root,v = piv.check(rec,p,i)
            xx = iv(0)
            one = iv(0)
            for j in range(n):
                res = -root*v[j]
                if j:
                    res += lo[j]*(v[j]-v[j-1])
                if j+1<n:
                    res += hi[j]*(v[j]-v[j+1])
                zero(res)
                one += p[j]*v[j]
                xx += p[j]*v[j]*x[j]
            zero(one)
            zero(xx)
            lam = L+gap*root
            spec.append(lam)
            raw = iv(rec['fast'][i])
            assert raw.lo>0 or raw.hi<0
            slow = raw/lam
            X,y = (U,b) if rec['to_U'][i] else (V,c)
            for j,z in enumerate(v):
                X[j] += raw*z
                y[j] += slow*z
    assert min(w.lo for arr in (U,V,b,c) for w in arr)>0
    mu = [z*u*v/Z for z,u,v in zip(p,b,c)]
    alpha = [z*u*v/Z for z,u,v in zip(p,b,V)]
    delta = [z*u*v/Z for z,u,v in zip(p,c,U)]
    P = [gap*C[i+1]*c[i]*b[i+1]/Z for i in range(n-1)]
    N = [gap*C[i+1]*b[i]*c[i+1]/Z for i in range(n-1)]
    for y in [mu,alpha,delta]:
        zero(vecsum(y)-1)
    for y in (P,N,alpha,delta,mu):
        assert min(z.lo for z in y)>0
    for i in range(n):
        r = alpha[i]-delta[i]
        if i:
            r += P[i-1]-N[i-1]
        if i+1<n:
            r += N[i]-P[i]
        zero(r)
    zero(vecsum(u*v/w for u,v,w in zip(alpha,delta,mu))-(1-a*a))
    def action(vec):
        q = []
        for i in range(n):
            cur = delta[i]*vec[i]
            if i:
                cur += N[i-1]*(vec[i]-vec[i-1])
            if i+1<n:
                cur += P[i]*(vec[i]-vec[i+1])
            q.append(cur/mu[i])
        return q
    # Independent physical recurrence. The identity itself follows from
    # disjoint support. Rescale by a row-sum bound to avoid cancellation.
    lim = max((delta[i]+2*(N[i-1] if i else 0)+2*(P[i] if i<n-1 else 0)).hi//mu[i].lo+1 for i in range(n))
    f = [iv(1)]*n
    for z in [L,M]:
        f = [t-z*q for t,q in zip(action(f),f)]
    for _ in range(n):
        zero(vecsum(v*w for v,w in zip(f,mu)),33)
        f = [v/lim for v in action(f)]
    J = lambda v,w:(v-w)*log(v/w)
    cut = [J(v,w) for v,w in zip(alpha,delta)]
    arc = [J(v,w) for v,w in zip(P,N)]
    cost = vecsum(cut)+vecsum(arc)
    other = vecsum((x-y)*log(v/u) for x,y,u,v in zip(alpha,delta,U,V))
    zero(cost-other,40)
    pairs = lambda q:[z.pair() for z in q]
    rank = sum(rec['to_U'])
    return dict(B=n,states=n+1,dim_f=2+rank,dim_r=n-rank,
                rate=(cost*7/20).pair(28),per_visit=cost.pair(28),
                jumps=(vecsum(P)+vecsum(N)).pair(20),spectrum=pairs(spec),
                mu=pairs(mu),alpha=pairs(alpha),delta=pairs(delta),P=pairs(P),N=pairs(N),
                entropy_A=pairs(cut),entropy_B=pairs(arc))


if __name__=='__main__':
    for f in sys.argv[1:]:
        data = check(json.loads(Path(f).read_bytes()))
        print(f,data['rate'],data['jumps'],flush=True)
