"""Exact coefficient checks for the ratio-four obstruction. Standard library."""
from fractions import Fraction as Q
from math import comb, factorial
from pathlib import Path
import json
import sys


def logarithm():
    # log 12 = 3 log 2 + log(3/2), using 2 atanh.
    def bounds(x):
        n = 8
        low = sum(2*x**(2*k+1)/(2*k+1) for k in range(n))
        return low, low+2*x**(2*n+1)/((2*n+1)*(1-x*x))
    a,b = bounds(Q(1,3))
    c,d = bounds(Q(1,5))
    assert Q("2.48") < 3*a+c < 3*b+d < Q("2.485")
    return list(map(str,(3*a+c, 3*b+d)))


def exponential():
    # Exact Laurent expansion of e^v (23D-11N)^2 D - (5D+7N)^2 N.
    def plus(*args):
        total = {}
        for f,value in args:
            for key,coef in value.items():
                total[key] = total.get(key,0)+f*coef
        return {k:v for k,v in total.items() if v}

    def multiply(*args):
        out = {(0,0):1}
        for a in args:
            b = {}
            for (j,k),val in a.items():
                for (l,h),coef in out.items():
                    key = j+l,k+h
                    b[key] = b.get(key,0)+coef*val
            out = b
        return out

    E = {(1,0):1}
    D = {(1,0):1,(-1,0):-1,(0,1):-2}
    N = {(1,0):2,(0,0):-2,(0,1):-2,(0,2):-1}
    A,B = plus((23,D),(-11,N)),plus((5,D),(7,N))
    V = plus((1,multiply(E,A,A,D)),(-1,multiply(B,B,N)))
    assert V.pop((4,0)) == 1
    assert all(abs(j)<=3 and k<=6 for j,k in V)
    cut = 96

    def deriv(n,absolute):
        return sum((abs(c)*abs(j)**(n-k) if absolute else c*j**(n-k)) *
                   comb(n,k)*factorial(k) for (j,k),c in V.items() if k<=n)
    v = [4**n+deriv(n,False) for n in range(cut)]
    assert v[:12] == [0]*12 and min(v[12:]) == v[12] == 3492720
    tail = Q(deriv(cut,True),4**cut)
    assert tail<1 and 3*(cut+1)<4*(cut+1-6)
    return {"coefficients_v_power_over_factorial":v,
            "tail_majorant_at_96":str(tail),
            "laurent_j_k_coefficient":[[j,k,v] for (j,k),v in sorted(V.items())]}


# Polynomials in y with coefficients in Q, ascending order.
class Poly:
    def __init__(self,*a):
        a = list(map(Q,a))
        while len(a)>1 and not a[-1]:
            a.pop()
        self.a = a

    def __add__(self,p):
        if not isinstance(p,Poly):
            p = Poly(p)
        v,w = self.a,p.a
        n = max(len(v),len(w))
        return Poly(*(a+b for a,b in zip(v+[0]*(n-len(v)),w+[0]*(n-len(w)))))

    __radd__ = __add__

    def __neg__(self):
        return Poly(*(-x for x in self.a))

    def __sub__(self,p):
        return self+(-p)

    def __rsub__(self,p):
        return -self+p

    def __mul__(self,p):
        if not isinstance(p,Poly):
            p = Poly(p)
        buf = [Q(0)]*(len(self.a)+len(p.a)-1)
        for i,x in enumerate(self.a):
            for j,y in enumerate(p.a):
                buf[i+j] += x*y
        return Poly(*buf)

    __rmul__ = __mul__

    def __pow__(self,n):
        out = Poly(1)
        for _ in range(n):
            out *= self
        return out

    def certificate(self,l,r):
        n = len(self.a)-1
        w = self.a
        # Monomials of p(l+(r-l)t), then Bernstein coefficients on [0,1].
        a = [sum(w[j]*comb(j,i)*l**(j-i)*(r-l)**i for j in range(i,n+1))
             for i in range(n+1)]
        b = [sum(a[i]*Q(comb(k,i),comb(n,i)) for i in range(k+1))
             for k in range(n+1)]
        assert min(b)>0,(l,r,b)
        return {"interval":list(map(str,(l,r))),"power":list(map(str,w)),
                "bernstein":list(map(str,b)),"minimum":str(min(b))}


def endpoints():
    y = Poly(0,1)
    r,s = Q("0.5519"),Q("0.552")
    a = Q(11,13)
    assert 2*r < a*(1+r*r) and a*(1+s*s) < 2*s
    t = Q("0.515")
    assert (1/t-1)**2 < 1-Q(1,9)
    U = 1-Q(2,3)*y**2-Q(2,15)*y**4
    D = Q(3,2)+Q(4,3)*y
    out = []
    for l,h,R in ((Q(0),s,D),(r,Q(9,10),D),(Q(9,10),Q(1),3*y)):
        B = 2+2*y**2+4*R+(R-Q(3,2)-Q(5,2)*y)*Q(16,3)*U
        if not l:
            C = R*B-8*(1+y)*y*(R+t)
        else:
            m = (-2-2*y**2+4*y*(1/a))*y+(y*(1/a)+Q(3,2)+Q(5,2)*y)*(
                4*y*(U-Q(1,5)*y**6)-Q("2.485")*(1-y**2))
            C = (1+r)*R*y*B+(R-t*y)*m-8*y*(1+y)**2*(s*R+t*y)
        out.append(C.certificate(l,h))
    return out


def compute():
    return {"log12_interval":logarithm(),"flux":exponential(),
            "endpoint_certificates":endpoints()}


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("usage: python -B ratio.py [--write]")
    answer = compute()
    p = Path(__file__).resolve().with_suffix(".json")
    if sys.argv[1:]:
        p.write_text(json.dumps(answer,indent=2)+"\n",encoding="utf-8",newline="\n")
    assert json.loads(p.read_bytes()) == answer
    print("first nonzero derivative",answer["flux"]["coefficients_v_power_over_factorial"][12])
    for c in answer["endpoint_certificates"]:
        print(c["interval"],"Bernstein minimum",c["minimum"])
