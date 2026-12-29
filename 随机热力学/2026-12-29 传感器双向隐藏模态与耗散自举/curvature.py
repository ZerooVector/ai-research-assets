"""Two interval proofs for weak signals. All endpoints are multiples of 10^(-22)."""
import json
import sys
from pathlib import Path
from math import isqrt
from fractions import Fraction as Q


class I:
    __slots__ = ('lo','hi')
    unit = 10**22
    def __init__(self,a,b=None):
        if isinstance(a, I):
            self.lo, self.hi = a.lo, a.hi
            return
        if b is None:b=a
        self.lo=(a*self.unit)//1
        self.hi=-((-b*self.unit)//1)
        assert type(self.lo)==int and type(self.hi)==int and self.lo<=self.hi
    @classmethod
    def make(cls,a,b):
        obj=cls.__new__(cls)
        obj.lo, obj.hi = a,b
        assert a<=b
        return obj
    def __add__(self,x):
        if type(x)!=I:x=I(x)
        return self.make(self.lo+x.lo,self.hi+x.hi)
    __radd__=__add__
    def __neg__(self):return self.make(-self.hi,-self.lo)
    def __sub__(self,x):return self+(-x)
    def __rsub__(self,x):return x+(-self)
    def __mul__(self,x):
        if type(x)!=I:x=I(x)
        if self.lo>=0 and x.lo>=0:a,b=self.lo*x.lo,self.hi*x.hi
        else:
            v=(self.lo*x.lo,self.lo*x.hi,self.hi*x.lo,self.hi*x.hi)
            a,b=min(v),max(v)
        return self.make(a//self.unit,-((-b)//self.unit))
    __rmul__=__mul__
    def __truediv__(self,x):
        if type(x)!=I:x=I(x)
        if x.lo<=0: raise ValueError("divisor")
        a,b=self.lo*self.unit,self.hi*self.unit
        return self.make(a//(x.hi if a>=0 else x.lo),
                         -((-b)//(x.lo if b>=0 else x.hi)))
    def __rtruediv__(self,x):return I(x)/self
    def __pow__(self,n):
        assert type(n)==int and n>=1
        if n==1:return self
        if n==2 and self.lo<0<self.hi:
            return self.make(0,max(self.lo**2,self.hi**2)//self.unit+1)
        return self*(self**(n-1))
    def sqrt(self):
        if self.lo<0:raise ValueError("root")
        return self.make(isqrt(self.lo*self.unit),isqrt(self.hi*self.unit)+1)

def test(y,w,v):
    H=1-y*w*w
    E=(1+y*w)*w/H
    J=(2+(1+y)*w)*w/H
    P=w*(1+w)/H
    g=1/w
    W=g*g-y
    q=v*y*w/(1+H.sqrt())
    p=g-q
    b=y*(1-v)*(1-v*y*w*w/(1+H.sqrt())**2)
    x0=1+y/3+y*y/5
    # x/d in [x0,x0+y^3/(7(1-y))]; B in [w²(1+2yw/3)/H,wE].
    X=I.make(x0.lo,(x0+y**3/(7*(1-y))).hi)
    B=I.make((w*w*(1+2*y*w/3)/H).lo,(w*E).hi)
    R0=1+(1-y)*(X-B)
    e=(1-2*J*q/R0).sqrt()
    R=R0/(1-y).sqrt()*e
    f=J/((1-y).sqrt()*e)
    a1=f**2/R
    a2=3*a1*a1/f
    a3=5*a2*a1/f
    B1=E-P*q
    C=P*P
    # U = sqrt((1-y)/W + 2*P*q + f^2*b)
    U=((1-y)/W+2*P*q+f*f*b).sqrt()
    t=(f*f-C)/(f*B1+P*U)
    M=(1+b*t*t).sqrt()
    N=(1+q)*t-b*a1
    if min(N.lo,t.lo,B1.lo)<=0: raise ValueError('pos')
    t1=(a1*M+P*t*M+P*p*t*t)/U
    M1=-t*N/U
    U1=(P+b*f*a1-p*f*f)/U
    N1=t+(1+q)*t1+2*p*a1-b*a2
    t2=(a2*M+a1*M1+P*t1*M+P*t*M1-P*t*t+2*p*P*t*t1-t1*U1)/U
    N2=2*t1+(1+q)*t2-2*a1+4*p*a2-b*a3
    M2=-t1*N/U-t*N1/U+t*N*U1/U**2
    ZZ=2*f*f*(1-4*p*f/R+4*(f/R)**2*b)
    S2=2*M2+a1-ZZ/N+(4*U*U1*N1+U*U*N2)/(N*N)-2*U*U*N1*N1/(N**3)
    return S2,N,t,R


# Truncated Taylor series in q. Entries are coefficients, not derivatives.
class Series:
    def __init__(self,a):
        if type(a)==Series: self.c=a.c
        elif type(a)==tuple: self.c=a
        else: self.c=(I(a),I(0),I(0))
    def __add__(self,x):return Series(tuple(a+b for a,b in zip(self.c,Series(x).c)))
    __radd__=__add__
    def __neg__(self):return Series(tuple(-a for a in self.c))
    def __sub__(self,x):return self+(-x)
    def __rsub__(self,x):return -self+x
    def __mul__(self,x):
        a,b,c=self.c
        d,e,f=Series(x).c
        return Series((a*d,a*e+b*d,a*f+b*e+c*d))
    __rmul__=__mul__
    def __truediv__(self,x):
        a,b,c=self.c
        d,e,f=Series(x).c
        t=a/d
        u=(b-e*t)/d
        return Series((t,u,(c-f*t-e*u)/d))
    def sqrt(self):
        a,b,c=self.c
        t=a.sqrt()
        u=b/(2*t)
        return Series((t,u,(c-u*u)/(2*t)))

def audit(y,w,v):
    g=1/w
    W=(1-y*w*w)/w**2
    P=(1+g)/W
    J=(1+2*g+y)/W
    H=1-y*w*w
    q=v*y*w/(1+H.sqrt())
    p=g-q
    b=y*(1-v)*(1-v*y*w*w/(1+H.sqrt())**2)
    xx=1+y/3+y*y/5+y**3/7
    X=I.make(xx.lo,(xx+y**4/(9*(1-y))).hi)
    B=I.make((w*w*(1+2*y*w/3)/H).lo,(w*w*(1+y*w)/H).hi)
    D=1/(1-y)+X-B
    Q0=Series((q,I(1),I(0)))
    b2=Series((b,-2*p,I(1)))
    R=((-Q0*(2*J)+D*(1-y))*D).sqrt()
    f=Series(D*J)/R
    A=-Q0*P+(1+y*w)*w/H
    U2=f*f*b2+Q0*(2*P)+(1-y)/W
    t=(f*f-P*P)/(A*f+U2.sqrt()*P)
    M=(b2*t*t+1).sqrt()
    N=t*(Q0+1)-b2*f*f/R
    Z=M*2-R-U2/N
    return 2*Z.c[2]

def grid(Y, W, V, method, w_min=Q(10,31)):
    worst = None
    smallest = [None]*3
    failed = 0
    for i in range(Y):
        for j in range(W):
            for k in range(V):
                y = I(Q(i,4*Y), Q(i+1,4*Y))
                step = (Q(2,5)-w_min)/W
                w = I(w_min+j*step,w_min+(j+1)*step)
                v = I(Q(k,V), Q(k+1,V))
                if method == "implicit":
                    val, n, t, r = test(y,w,v)
                    for l, a in enumerate([n,t,r]):
                        if smallest[l] is None or a.lo < smallest[l]:
                            smallest[l] = a.lo
                else:
                    val = audit(y,w,v)
                if val.hi >= 0:
                    failed += 1
                if worst is None or val.hi > worst[0]:
                    worst = (val.hi, [i,j,k])
    return dict(method=method, w_min=str(w_min), w_max="2/5", boxes=[Y,W,V], count=Y*W*V, unresolved=failed,
                upper_times_unit=worst[0], index=worst[1], lower_N_t_R_times_unit=smallest)


def run():
    rows = [grid(10,10,10,"implicit"), grid(24,32,12,"Taylor")]
    for r in rows:
        assert r["unresolved"] == 0 and r["upper_times_unit"] < -10*I.unit
    assert min(rows[0]["lower_N_t_R_times_unit"]) > 0
    # Earlier Taylor boxes may contain both signs. Reproduce via --coarse.
    return dict(unit=I.unit, passed=rows, coarse_w_min="1/3", coarse_w_max="2/5",
                coarse_Taylor=[dict(boxes=a,unresolved=b) for a,b in [
                    ([8,8,8],512), ([12,10,8],696), ([16,16,8],550), ([20,24,10],30)]])


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--write"], ["--coarse"]):
        raise RuntimeError("Use without -O. Options: --write or --coarse.")
    data = run()
    if sys.argv[1:] == ["--coarse"]:
        for r in data["coarse_Taylor"]:
            assert grid(*r["boxes"], "Taylor",Q(1,3))["unresolved"] == r["unresolved"]
    path = Path(__file__).with_suffix(".json")
    if sys.argv[1:] == ["--write"]:
        path.write_text(json.dumps(data,indent=2)+"\n", encoding="utf8", newline="\n")
    assert json.loads(path.read_bytes()) == data
    print("Weak signal: 1000 implicit and 9216 Taylor boxes passed.")
