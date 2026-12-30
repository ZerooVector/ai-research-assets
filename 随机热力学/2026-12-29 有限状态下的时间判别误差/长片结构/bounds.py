"""Outward integer enclosures for the long-movie examples at v=1. No floats."""
from fractions import Fraction as Q
from functools import lru_cache
from math import factorial
from pathlib import Path
import json
import sys

if not __debug__:
    raise RuntimeError("Enable assertions for replay.")
ROOT = Path(__file__).resolve().parent
S = 10**40


def up(a,b):
    assert b>0
    return -((-a)//b)


def box(x):
    if isinstance(x,I):
        return x
    assert type(x) in (int,Q,str)
    z = Q(x)*S
    return I(z//1,up(z.numerator,z.denominator))


class I:
    __slots__ = "l","h"
    def __init__(self,l,h):
        assert type(l)==type(h)==int and l<=h
        self.l,self.h = l,h

    def __neg__(self):
        return I(-self.h,-self.l)

    def __add__(self,y):
        y=box(y)
        return I(self.l+y.l,self.h+y.h)

    __radd__=__add__

    def __sub__(self,y):
        return self+-box(y)

    def __rsub__(self,y):
        return -self+y

    def __mul__(self,y):
        if type(y)==int:
            if y<0:
                return -self*(-y)
            return I(self.l*y,self.h*y)
        y=box(y)
        p=[a*b for a in [self.l,self.h] for b in [y.l,y.h]]
        return I(min(p)//S,up(max(p),S))

    __rmul__=__mul__

    def __truediv__(self,y):
        if type(y)==int and y>0:
            return I(self.l//y,up(self.h,y))
        y=box(y)
        assert y.l>0
        return self*I(S*S//y.h,up(S*S,y.l))

    def __rtruediv__(self,y):
        return box(y)/self

    def __pow__(self,n):
        assert type(n)==int and 0<=n<=8
        y=box(1)
        for _ in range(n):
            y=y*self
        return y

    def show(self,n=18):
        def fmt(i):
            return ("-" if i<0 else "")+str(abs(i)//10**n)+"."+str(abs(i)%10**n).zfill(n)
        return [fmt(self.l*10**n//S),fmt(up(self.h*10**n,S))]


def exp(x):
    """Range reduction, order-24 Taylor on |x|<=1/8, then squaring."""
    x=box(x)
    k=0
    while 8*max(abs(x.l),abs(x.h))>S:
        x=x/2
        k+=1
    assert 2*S<8**25*factorial(25)
    y=box(1)
    for j in range(24,0,-1):
        y=1+x*y/j
    y+=I(-1,1)
    assert y.l>0
    for _ in range(k):
        y=I(y.l*y.l//S,up(y.h*y.h,S))
    return y


def log12(x):
    z=(x-1)/(x+1)
    # Enclosed z lies within 0.34. The geometric bound includes both signs.
    assert 100*max(abs(z.l),abs(z.h))<=34*S
    w=z*z
    y=box(0)
    for j in range(99,0,-2):
        y=box(Q(1,j))+y*w
    assert 3*S*34**101<100**101
    return 2*z*y+I(-1,1)


LN2=log12(box(2))


def log(x):
    x=box(x)
    assert x.l>0
    k=0
    while x.l<S:
        x=x*2
        k-=1
    while x.l>=2*S:
        x=x/2
        k+=1
    return k*LN2+log12(x)


def invtan(m):
    a=sum(Q((-1)**k,(2*k+1)*m**(2*k+1)) for k in range(40))
    return I(box(a).l,box(a+Q(1,81*m**81)).h)


PI=16*invtan(5)-4*invtan(239)
E=exp(1)
C=(E+1/E)/2
H=(E-1/E)/2
D=H*C+1
T=(E-1)/(E+1)
C2=(H*C-1)/D
assert S<H.l<H.h<2*S and H.h<C.l<C.h<2*S and C2.l>0


def price(z):
    """z encloses exp(1-u)."""
    t,w=z
    return 1-((H+C)*(w+1/w)-H*t*(w-1/w))/(2*D)


def c(u):
    t=1-box(u)
    return price((t,exp(t)))


@lru_cache(None)
def trig(n):
    """Table of intervals for cos(2*pi*j/n)."""
    t=2*PI/n
    assert t.h*8<=S
    a,b=box(0),box(0)
    w=box(1)
    for i in range(25):
        if i%2:
            b+=w*((-1)**(i//2))/factorial(i)
        else:
            a+=w*((-1)**(i//2))/factorial(i)
        w=w*t
    # derivative bounded by one
    assert factorial(25)*8**25>S
    a+=I(-1,1)
    b+=I(-1,1)
    # A single fixed rotation, including its error. No floating-point tables.
    p,q=(a.l+a.h)//2,(b.l+b.h)//2
    err=(a.h-a.l+1)//2+(b.h-b.l+1)//2
    x,y=S,0
    ans=[]
    for j in range(n):
        assert abs(x)<=2*S and abs(y)<=2*S
        r=(4*err+2)*j
        ans.append(I(max(-S,x-r),min(S,x+r)))
        x,y=(x*p-y*q)//S,(x*q+y*p)//S
    assert abs(x-S)+abs(y)<=2*(4*err+2)*n
    return ans


def check(name,res):
    buf=json.dumps(res,indent=2,ensure_ascii=False)+"\n"
    p=ROOT/name
    if sys.argv[1:]==["--write"]:
        p.write_text(buf,encoding="utf8",newline="\n")
    else:
        assert len(sys.argv)==1 and p.read_text(encoding="utf8")==buf,name
    print(name,"OK",flush=True)
