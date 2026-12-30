"""Outward fixed-grid arithmetic. Closed finite intervals with scale 10**36."""
from math import factorial, isqrt
from functools import lru_cache
from fractions import Fraction

UNIT = 10**36


def floor_div(x,y):
    return x//y


def ceil_div(x,y):
    return -((-x)//y)


class I:
    __slots__ = ("a","b")

    def __init__(self,a,b):
        assert isinstance(a,int) and isinstance(b,int) and a<=b
        self.a,self.b = a,b

    def __repr__(self):
        return "I(%s,%s)"%(self.a,self.b)

    def __add__(self,o):
        if type(o) is int:
            return I(self.a+UNIT*o,self.b+UNIT*o)
        if not isinstance(o,I):
            return NotImplemented
        return I(self.a+o.a,self.b+o.b)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.b,-self.a)

    def __sub__(self,o):
        return self+(-o)

    def __rsub__(self,o):
        return (-self)+o

    def __mul__(self,o):
        if type(o) is int:
            return I(self.a*o,self.b*o) if o>=0 else I(self.b*o,self.a*o)
        if not isinstance(o,I):
            return NotImplemented
        a,b,c,d = self.a,self.b,o.a,o.b
        if a>=0 and c>=0:
            return I(a*c//UNIT,ceil_div(b*d,UNIT))
        v = a*c,a*d,b*c,b*d
        return I(min(v)//UNIT,ceil_div(max(v),UNIT))

    __rmul__ = __mul__

    def __truediv__(self,o):
        if type(o) is int and o>0:
            return I(self.a//o,ceil_div(self.b,o))
        if not isinstance(o,I):
            return NotImplemented
        if not o.a>0:
            raise ZeroDivisionError(o)
        return I((self.a*UNIT)//(o.b if self.a>=0 else o.a),
                 ceil_div(self.b*UNIT,o.a if self.b>=0 else o.b))

    def __rtruediv__(self,o):
        if type(o) is int:
            return (ONE*o)/self
        return NotImplemented

    def sqrt(self):
        return I(isqrt(self.a*UNIT),isqrt(self.b*UNIT)+1)

    def point(self,high):
        a = self.b if high else self.a
        return I(a,a)

    def split(self):
        m = (self.a+self.b)//2
        assert self.a<m<self.b
        return I(self.a,m),I(m,self.b)

    def sq(self):
        return I(0 if self.a<=0<=self.b else min(self.a**2,self.b**2)//UNIT,
                 ceil_div(max(self.a**2,self.b**2),UNIT))


ZERO,ONE = I(0,0),I(UNIT,UNIT)


def iv(a,b=None):
    lo = Fraction(a)*UNIT
    hi = Fraction(a if b is None else b)*UNIT
    return I(lo.numerator//lo.denominator,ceil_div(hi.numerator,hi.denominator))


@lru_cache(maxsize=8192)
def exp_small(u):
    # 0 <= x <= 1. Taylor polynomial of degree 34. Error < one grid unit.
    assert 0<=u<=UNIT and 3*UNIT<factorial(35)
    x = I(u,u)
    value = ONE
    for j in range(34,0,-1):
        value = 1+x*value/j
    return I(value.a,value.b+1)


def exponential(x):
    """0 <= x <= 32."""
    assert 0<=x.a<=x.b<=32*UNIT
    y = x/32
    e = I(exp_small(y.a).a,exp_small(y.b).b)
    for _ in range(5):
        e = e.sq()
    return e


class Jet:
    """Interval value and two ordinary derivatives with respect to z."""
    __slots__ = ("v","d","e")

    def __init__(self,v,d=ZERO,e=ZERO):
        self.v,self.d,self.e = v,d,e

    def __add__(self,o):
        if isinstance(o,Jet):
            return Jet(self.v+o.v,self.d+o.d,self.e+o.e)
        return Jet(self.v+o,self.d,self.e)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.v,-self.d,-self.e)

    def __sub__(self,o):
        return self+(-o)

    def __rsub__(self,o):
        return (-self)+o

    def __mul__(self,o):
        if not isinstance(o,Jet):
            return Jet(self.v*o,self.d*o,self.e*o)
        return Jet(self.v*o.v,
                   self.v*o.d+self.d*o.v,
                   self.v*o.e+2*self.d*o.d+self.e*o.v)

    __rmul__ = __mul__

    def __truediv__(self,o):
        if not isinstance(o,Jet):
            return Jet(self.v/o,self.d/o,self.e/o)
        v = self.v/o.v
        d = (self.d-v*o.d)/o.v
        return Jet(v,d,(self.e-v*o.e-2*d*o.d)/o.v)

    def __rtruediv__(self,o):
        return Jet(ONE*o)/self

    def sqrt(self):
        v = self.v.sqrt()
        d = self.d/(2*v)
        return Jet(v,d,(self.e-2*d.sq())/(2*v))

    def first(self):
        # Discard the second derivative of the result. Only its v,d may be used.
        return Jet(self.d,self.e)
