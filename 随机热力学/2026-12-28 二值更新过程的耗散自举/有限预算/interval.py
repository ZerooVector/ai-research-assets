"""Fixed-point outward intervals and first derivatives. Python standard library."""
from math import isqrt
from functools import lru_cache
from decimal import Decimal

if not __debug__:
    raise RuntimeError("Interval checks require active assertions. Do not use -O.")
S=10**72

def scale(u):
    if isinstance(u,int):
        return u*S
    if isinstance(u,str):
        a,b=Decimal(u).as_integer_ratio()
        assert S%b==0
        return a*(S//b)
    raise TypeError(u)

def text(q):
    t='-' if q<0 else ''
    i,j=divmod(abs(q),S)
    return t+str(i)+'.'+str(j).zfill(72)

def reduced(a,b):
    assert 0<=a*3<=b
    if not a:
        return 0,0
    x=a*S//b
    z=x*x//S
    v=0
    for k in range(175,0,-2):
        v=S//k+v*z//S
    u=2*v*x//S
    return u,u+100

@lru_cache(8192)
def logpt(q):
    assert q>0
    a,b,i=q,S,0
    while a>=b*2:
        b*=2
        i+=1
    while a<b:
        a*=2
        i-=1
    v,w=reduced(a-b,a+b)
    return v+i*L2 if i>=0 else v+i*H2,w+i*H2 if i>=0 else w+i*L2

L2,H2=reduced(1,3)

class I:
    __slots__=('l','h')
    def __init__(self,l,h=None):
        if h is None:
            self.l=self.h=scale(l)
        else:
            assert isinstance(l,int) and isinstance(h,int) and l<=h
            self.l=l
            self.h=h
    def __repr__(self):
        return '['+text(self.l)+','+text(self.h)+']'
    def __float__(self):
        return (self.l+self.h)/(2*S)
    def __neg__(self):
        return I(-self.h,-self.l)
    def __add__(self,o):
        if type(o)==I:
            return I(self.l+o.l,self.h+o.h)
        if isinstance(o,int):
            return I(self.l+o*S,self.h+o*S)
        return NotImplemented
    __radd__=__add__
    def __sub__(self,o):
        return self+(-o)
    def __rsub__(self,o):
        return (-self)+o
    def __mul__(self,o):
        if type(o)==I:
            a,b,c,d=self.l*o.l,self.l*o.h,self.h*o.l,self.h*o.h
            return I(min(a,b,c,d)//S,-(-max(a,b,c,d)//S))
        if isinstance(o,int):
            return I(o*self.l,o*self.h) if o>=0 else I(o*self.h,o*self.l)
        return NotImplemented
    __rmul__=__mul__
    def inv(self):
        assert self.l*self.h>0
        return I(S*S//self.h,-(-S*S//self.l))
    def __truediv__(self,o):
        if type(o)==I:
            return self*o.inv()
        if isinstance(o,int):
            if o<0:
                return -self/(-o)
            return I(self.l//o,-(-self.h//o))
        return NotImplemented
    def __rtruediv__(self,o):
        return o*self.inv()
    def log(self):
        return I(logpt(self.l)[0],logpt(self.h)[1])
    def sq(self):
        u=self*self
        return I(max(0,u.l),u.h)
    def mid(self):
        q=(self.l+self.h)//2
        return I(q,q)
    def plusminus(self,r):
        return I(self.l-r,self.h+r)
    def absmax(self):
        return max(abs(self.l),abs(self.h))
    def root(self):
        return I(isqrt(self.l*S),isqrt(self.h*S)+1)

def point(x):
    return I(x,x)

class J:
    """A scalar and n partial derivatives."""
    __slots__=('p','g')
    def __init__(self,p,g):
        self.p=p
        self.g=g
    def __neg__(self):
        return J(-self.p,[-a for a in self.g])
    def __add__(self,o):
        if type(o)==J:
            return J(self.p+o.p,[a+b for a,b in zip(self.g,o.g,strict=True)])
        return J(self.p+o,self.g)
    __radd__=__add__
    def __sub__(self,o):
        return self+(-o)
    def __rsub__(self,o):
        return (-self)+o
    def __mul__(self,o):
        if type(o)==J:
            return J(self.p*o.p,[a*o.p+self.p*b for a,b in zip(self.g,o.g,strict=True)])
        return J(self.p*o,[a*o for a in self.g])
    __rmul__=__mul__
    def inv(self):
        f=1/self.p
        return J(f,[-f*f*a for a in self.g])
    def __truediv__(self,o):
        if type(o)==J:
            return self*o.inv()
        return J(self.p/o,[a/o for a in self.g])
    def __rtruediv__(self,o):
        return o*self.inv()
    def log(self):
        return J(self.p.log(),[a/self.p for a in self.g])

def variables(xs):
    return [J(x,[I(int(i==j)) for j in range(len(xs))]) for i,x in enumerate(xs)]

a=I(19)/21
def G(y):
    return -2*y-a*(1+y*y)
def t(y):
    return 1-a*y
def H(y):
    return 1/y-1-y.log()
def D(y):
    return y+1/y-2
