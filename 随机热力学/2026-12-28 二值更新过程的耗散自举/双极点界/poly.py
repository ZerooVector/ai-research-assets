"""Exact integer polynomials with one shared denominator, lowest degree first."""
from fractions import Fraction as Q
from math import comb, gcd, lcm


def conv(x,y):
    z=[0]*(len(x)+len(y)-1)
    for i,a in enumerate(x):
        if a:
            for j,b in enumerate(y):
                if b:
                    z[i+j]+=a*b
    return z


class P:
    def __init__(self,a,d=1):
        if isinstance(a,(Q,int)):
            d*=Q(a).denominator
            a=[Q(a).numerator]
        while len(a)>1 and a[-1]==0:
            a.pop()
        assert d>0 and all(type(b)==int for b in a)
        s=gcd(d,*a)
        self.a=[b//s for b in a]
        self.d=d//s

    def __neg__(self):
        return P([-b for b in self.a],self.d)

    def __add__(self,other):
        b=poly(other)
        d=lcm(self.d,b.d)
        a=[0]*max(len(self.a),len(b.a))
        for p in (self,b):
            c=d//p.d
            for i,x in enumerate(p.a):
                a[i]+=c*x
        return P(a,d)

    __radd__=__add__

    def __sub__(self,other):
        return self+(-other)

    def __rsub__(self,other):
        return other+(-self)

    def __mul__(self,other):
        if isinstance(other,P):
            return P(conv(self.a,other.a),self.d*other.d)
        c=Q(other)
        return P([c.numerator*t for t in self.a],self.d*c.denominator)

    __rmul__=__mul__

    def __truediv__(self,other):
        return self*(1/Q(other))

    def __pow__(self,n):
        assert isinstance(n,int) and n>=0
        if not n:
            return poly(1)
        h=self**(n//2)
        return h*h if n%2==0 else h*h*self

    def dx(self):
        return P([i*a for i,a in enumerate(self.a) if i] or [0],self.d)

    def val(self,x):
        y=0
        for a in self.a[::-1]:
            y=y*x+a
        return y/self.d if not isinstance(y,int) else Q(y,self.d)

    def prim(self):
        d=lcm(*range(1,len(self.a)+1))
        return P([0]+[a*(d//(i+1)) for i,a in enumerate(self.a)],self.d*d)

    def du(self):
        # Exact division by 1-x^2.
        a=self.a.copy()
        for i in range(2,len(a)):
            a[i]+=a[i-2]
        assert a[-2:]==[0,0]
        return P(a[:-2] or [0],self.d)

    def even(self):
        assert all(v==0 for v in self.a[1::2])
        return P(self.a[::2],self.d)

    def unit_bern(self):
        n=len(self.a)-1
        h=[comb(n,i) for i in range(n+1)]
        d=lcm(*h)
        c=[b*(d//e) for e,b in zip(h,self.a)]
        return Padded([sum(comb(i,j)*v for j,v in enumerate(c[:i+1]))
                       for i in range(n+1)],d*self.d)


def poly(x):
    if isinstance(x,P):
        return x
    x=Q(x)
    return P([x.numerator],x.denominator)


class Padded:
    def __init__(self,a,d):
        self.a=a
        self.d=d

    def halves(self):
        # de Casteljau at 1/2, without rational division
        a=self.a
        n=len(a)-1
        left=[];right=[]
        while a:
            left.append(a[0]<<(len(a)-1))
            right.append(a[-1]<<(len(a)-1))
            a=[p+q for p,q in zip(a,a[1:])]
        return Padded(left,self.d<<n),Padded(right[::-1],self.d<<n)

    def pos(self,depth=0):
        lo=min(self.a)
        if lo>0:
            return 1,Q(lo,self.d),depth
        if depth>=30 or min(self.a[0],self.a[-1])<=0:
            raise ArithmeticError("failed positivity test")
        (i,x,h),(j,y,k)=[e.pos(depth+1) for e in self.halves()]
        return i+j,min(x,y),max(h,k)


X=P([0,1])
U=1-X*X


def basis(n,cheb=False):
    a,b=poly(1),X
    yield a
    if n:
        yield b
    for k in range(1,n):
        a,b=b,2*X*b-a if cheb else ((2*k+1)*X*b-k*a)/(k+1)
        yield b


def series(values,odd=False,cheb=False):
    stop=2*(len(values)-1)+int(odd)
    return sum(Q(values[i//2])*a for i,a in enumerate(basis(stop,cheb)) if i%2==odd)


def certificate(data):
    r,b,d,c=[Q(data["frequency"][key]) for key in ("r","b","d","c")]
    assert r>0 and 0<b<d<c
    g,h,k=r*b*(c-b)/(d-b),r*d*(c-d)/(d-b),(c-b)*(c-d)/(r*c)
    eta=b*d/(9*r*c)
    assert 0<eta<1
    T1=series(data["t1"])
    T2=series(data["t2"],True)
    m=1-(g*T1**2+k*T2**2)/h
    D=h*d-g*b*T1**2-k*c*T2**2
    zpp=series(data["zpp"],cheb=True)
    z=1+zpp.prim().prim()
    a=(g*T1.dx()**2+k*T2.dx()**2)/h
    pic=-zpp*m**2-z*(m*a+m.dx()**2/4)
    tests={name:p.even().unit_bern().pos() for name,p in
           [("m",m),("D",D),("z",z),("Picone",pic)]}
    f=series(data["f"]);q=series(data["p"],True)
    F=U*f;G=U*q
    S=((g*T1*F.dx().dx()+k*T2*G.dx().dx())/h).prim().prim()
    S=S-S.val(1)
    s=S.du()
    slack=U**6*series(data["slack"])
    ell=h*(1-d*s)-g*T1*(1-b*f)-k*T2*(X-c*q)
    A=r+X**2/r+g*(b*f*f-2*f)+k*(c*q*q-2*X*q)+h*(2*s-d*s*s)+slack**2
    M=U*(A*D+ell*ell)/6
    J=M.dx()*D-M*D.dx()
    C=Q(data["C"])
    B=X*J-M*D-C*D**2
    E=g*F.dx()**2+k*G.dx()**2-h*S.dx()**2
    R=1-eta*X**2
    numerator=R*(J**2+D**4*E)+eta*B**2
    denominator=R*D**4
    numerator.even();denominator.even()
    return numerator,denominator,tests,dict(locals())
