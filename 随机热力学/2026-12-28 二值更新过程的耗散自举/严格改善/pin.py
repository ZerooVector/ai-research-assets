"""Polynomial identity for pinned components sharing a cancelled mode."""
from fractions import Fraction as Q
from pathlib import Path
import sys
import json
from budget import retain
from rational import inv,mul,plus,scale,outer,act,dot,eye,vec,times,decimals

L,M=Q(4,3),Q(2)
R=Q(11,3)
# Polynomials in increasing order.
def multiply(*f):
    out=[Q(1)]
    for p in f:
        c=[Q(0)]*(len(out)+len(p)-1)
        for i,x in enumerate(out):
            for j,y in enumerate(p):
                c[i+j]+=x*y
        out=c
    return out


def value(p,z):
    return sum(a*z**i for i,a in enumerate(p))


def fit(points):
    n=len(points)
    return act(inv([[Q(z)**i for i in range(n)] for z,y in points]),[y for z,y in points])


def check():
    inputs=[]
    k=Q(1,150)
    c=L*L*(M-1)/(M-L)
    w=M*M*(L-1)/(M-L)
    f=lambda z:c/(z+L)-w/(z+M)
    # Two strictly positive transfer blocks with an oppositely signed mode at -R.
    E=[1,1,-2]
    F=[1,-1,0]
    g=[1,1,1]
    p=Q(1,2)
    # Choose positive cuts with product ratio w/c by adjusting direction E.
    def block(u,sign):
        s0=L+u*(1+sign)
        s1=M+u*(3+sign)
        s2=R+u*(5+sign)
        rates=[s0,s1,s2]
        proj=lambda h:scale(1/dot(h,h),outer(h,h))
        X=vec(g,times(Q(-4,5),E),times(Q(1,40),F))
        Y=vec(times(p*c/3,g),times(p*w*5/24,E),times(sign*k*20,F))
        assert min(X+Y)>0
        S=plus(*(scale(-s,proj(h)) for h,s in zip([g,E,F],rates,strict=True)))
        assert min(S[i][j] for i in range(3) for j in range(3) if i!=j)>0
        t=L/s0
        return scale(t,S),times(t,X),Y,[s*t for s in rates]
    def calc(z,data):
        return sum(dot(y,act(inv(plus(scale(z,eye(3)),scale(-1,S))),x)) for S,x,y,_ in data)
    base=[block(Q(0),s) for s in (-1,1)]
    for j in range(8):
        assert calc(Q(j),base)==f(Q(j))
    for u in (Q(1,1000),Q(1,10**12)):
        data=[block(u,s) for s in (-1,1)]
        assert all(t[3][0]==L for t in data)
        poles=[L,M]+[r for t in data for r in t[3][1:]]
        den=multiply(*[[r,1] for r in poles])
        def target(z):
            return calc(z,data)-f(z)
        points=[(Q(z),target(Q(z))*value(den,Q(z))) for z in range(6)]
        a=fit(points)
        slow=value(a,-L)/multiply(*[[r-L] for r in poles[1:]])[0]
        assert slow==sum((L/(L+u*(1+s))-1)*p*c for s in (-1,1))
        stable=multiply(*[[r,1] for r in poles[1:]])
        b=fit([(Q(z),value(stable,Q(z))*(target(Q(z))-slow/(Q(z)+L))) for z in range(5)])
        A=eye(5)[1:]+[times(-1,stable[:-1])]
        for j in range(13):
            z=Q(j)
            c0=dot(b,act(inv(plus(scale(z,eye(5)),scale(-1,A))),eye(5)[-1]))
            assert c0+slow/(z+L)==target(z)==value(a,z)/value(den,z)
        inputs.append(decimals(dict(step=u,poles=poles,slow=slow,den=den,
                                  numerator=a,stable_row=b,companion=A,
                                  components=data)))
    return inputs


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise SystemExit("python -B pin.py [--write]")
    out=check()
    retain("pin.json",json.dumps(out,indent=1)+"\n",bool(sys.argv[1:]))
    print([row["slow"] for row in out])
