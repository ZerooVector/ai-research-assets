"""Fourth-order selection at fixed jump entropy. Rational intervals only."""
from arith import ROOT, F, emit, shown
from four import mark, EDGES, polynomial, tanh
import json

# The grid is much finer than any error claimed in this file.
B = 10**70


class Iv:
    def __init__(self,a,b=None):
        if isinstance(a,Iv):
            self.l,self.r = a.l,a.r
        else:
            self.l,self.r = F(a),F(b if b is not None else a)
        assert self.l<=self.r
        self.l = F((self.l*B)//1,B)
        self.r = F(-((-self.r*B)//1),B)

    def __add__(self,a):
        a = Iv(a)
        return Iv(self.l+a.l,self.r+a.r)
    __radd__ = __add__

    def __neg__(self):
        return Iv(-self.r,-self.l)

    def __sub__(self,a):
        return self+(-a)

    def __rsub__(self,a):
        return (-self)+a

    def __mul__(self,a):
        a = Iv(a)
        q = [x*y for x in [a.l,a.r] for y in [self.l,self.r]]
        return Iv(min(q),max(q))
    __rmul__ = __mul__

    def __truediv__(self,a):
        a = Iv(a)
        assert a.l>0
        return self*Iv(1/a.r,1/a.l)

    def __rtruediv__(self,a):
        return Iv(a)/self

    def __pow__(self,n):
        assert type(n)==int and n>0
        v = self
        for _ in range(n-1):
            v = v*self
        return v

    def __abs__(self):
        return Iv(0 if self.l<=0<=self.r else min(abs(self.l),abs(self.r)),
                  max(abs(self.l),abs(self.r)))

    def show(self,k=18):
        return shown(self.l,self.r,k)

    def mid(self):
        return (self.l+self.r)/2


def anchor(n):
    if n==4:
        a,b = F(1),F(2)
        for _ in range(175):
            z = (a+b)/2
            if polynomial(z)>0:
                b = z
            else:
                a = z
        assert polynomial(a)<0<polynomial(b) and b-a<F(1,10**52)
        u,v = mark(a)
        w = [t/sum(u) for t in u]
        # Bound exact parameters using the rational formulas at both endpoints
        # before normalization. For the marks use positive interval operations.
        r = Iv(a,b)
        z = [1+r,r,Iv(1),r,1+r,1+2*r]
        t = [Iv(0)]+[x*y/(x+y) for x,y in zip(z[:4],z[1:5])]+[Iv(0)]
        m = [(-1)**i*(t[i]+t[i+1])/(4*z[i]) for i in range(5)]+[Iv(0)]
        return EDGES,w,v,[x/sum(z) for x in z],m
    assert n in (6,8)
    doc = json.loads((ROOT/("six.json" if n==6 else "eight.json")).read_bytes())["optimum"]
    w,y = (list(map(F,doc[k])) for k in ("weights","centered_quantiles"))
    r = F(1,10**(47 if n==6 else 49))
    b = F(1,10**(52 if n==6 else 57))
    return doc["ordered_pairs"],w,y,[Iv(u-r,u+r) for u in w],[Iv(u-b,u+b) for u in y]


def features(es,w,y):
    p,a,z = [],[],[]
    n = 1+max(max(e) for e in es)
    for i in range(n):
        J = [j for j,e in enumerate(es) if i in e]
        s = sum(w[j] for j in J)/2
        p.append(s)
        a.append(sum(w[j]*y[j] for j in J)/(2*s))
        z.append(sum(w[j]*w[k]*abs(y[j]-y[k]) for j in J for k in J
                     if j<k and es[j].index(i)==es[k].index(i))/(2*s*s))
    m2,m3 = [sum(t*v**k for t,v in zip(w,y)) for k in (2,3)]
    t = [v-2*m2 for v in z]
    var = lambda s:sum(b*(x+s*h)**2 for b,x,h in zip(p,a,t))
    cov = sum(b*x*h for b,x,h in zip(p,a,t))
    return p,a,z,m2,m3,var(1),var(-1),cov


def certify(n):
    es,w,y,W,Y = anchor(n)
    P,A,Z,m,c,V,U,H = features(es,W,Y)
    assert abs(sum(P)-1).r<F(1,10**40)
    assert abs(sum(x*z for x,z in zip(P,Z))-2*m).r<F(1,10**40)
    assert abs(sum(x*z for x,z in zip(P,A))).r<F(1,10**40)
    assert abs(V-U-4*H).r<F(1,10**40)
    assert min(U.l,V.l)>0
    # Difference between plus and minus optima divided by 12 lambda.
    # The multiplier of the third moment is 2 + 8 u^2/(3 (1-u^2)).
    s = 1 if n==4 else -1
    assert (s*(H-2*c)).l>0 and (-s*c).l>0
    assert V.l>0 and U.l>0
    u = Iv(*tanh(F(1)))
    d = u+1-u**2
    lam = (1-u**2)*d/(2*u)
    val = 8*u*d+12*lam
    rows = {}
    for sign,T,D in [(1,V,U),(-1,U,V)]:
        scaled = -18*m-val*sign*c+3*lam*T
        bump = 3*lam*D
        slope = [-x*lam*(sign*a+z-2*m)/2 for x,a,z in zip(P,A,Z)]
        assert abs(sum(slope)).r<F(1,10**20)
        rows[str(sign)] = dict(tuned=scaled.show(),equal=(scaled-bump).show(),
                               gain=bump.show(),mass_slopes=[h.show() for h in slope])
    win = rows[str(s)]
    assert F(win["tuned"][0])>F(rows[str(-s)]["tuned"][1])
    return dict(N=n,score=(12*m).show(32),mass=[a.show(22) for a in P],
                a=[a.show(22) for a in A],mix=[v.show(22) for v in Z],
                mean_cube=c.show(27),covariance=H.show(27),
                V_plus=V.show(27),V_minus=U.show(27),
                weak_signal_selector=(H-2*c).show(27),
                selected_sign=s,v_one=rows)


def run():
    samples = []
    for k in range(1,21):
        # Independent rank calculation on the regular displacement tournament.
        n = 2*k+1
        es = [(i,(i+j)%n) for i in range(n) for j in range(1,k+1)]
        w = [F(1,n*k)]*len(es)
        y = [F(2*j-1-k,2*k) for i in range(n) for j in range(1,k+1)]
        p,a,z,m,c,V,U,H = features(es,w,y)
        assert 12*m==1-F(1,k*k) and not any([c,V,U,H]+a)
        assert all(v==2*m for v in z)
        samples.append(dict(N=n,R=12*m,Q=-18*m))
    return dict(even=[certify(n) for n in [4,6,8]],odd=samples)


if __name__=="__main__":
    emit("fourth.json",run())
