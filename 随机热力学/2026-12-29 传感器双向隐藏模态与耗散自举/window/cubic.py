"""Coefficientwise proof checks in Q[g,u,d]. No symbolic engine needed."""
from collections import defaultdict
from fractions import Fraction as F
import json
from pathlib import Path
import sys
here=Path(__file__).resolve().parent


class Poly:
    def __init__(self,o):
        if isinstance(o,Poly):
            self.terms=o.terms
        elif isinstance(o,dict):
            self.terms={m:v for m,v in o.items() if v}
        else:
            self.terms={(0,0,0):o} if o else {}

    def __add__(self,t):
        out=defaultdict(int,self.terms)
        for m,v in Poly(t).terms.items():
            out[m]+=v
        return Poly(out)

    __radd__=__add__

    def __neg__(self):
        return Poly({k:-v for k,v in self.terms.items()})

    def __sub__(self,t):
        return self+(-t)

    def __rsub__(self,t):
        return -self+t

    def __mul__(self,t):
        out=defaultdict(int)
        other=Poly(t).terms
        for (a,b,c),v in self.terms.items():
            for (i,j,k),w in other.items():
                out[a+i,b+j,c+k]+=v*w
        return Poly(out)

    __rmul__=__mul__

    def __truediv__(self,t):
        return self*F(1,t)

    def __pow__(self,k):
        assert type(k)==int and k>=0
        if k==0:return Poly(1)
        return (self*self)**(k//2)*(self if k%2 else 1)

    def reduced(self):
        # Substitute d^2 = g(gu-1)/S, multiply through by S^degree.
        degree=max([k//2 for _,_,k in self.terms]+[0])
        out=Poly(0)
        for j in range(degree+1):
            part=Poly({(a,b,c%2):v for (a,b,c),v in self.terms.items() if c//2==j})
            out+=part*(g*(g*u-1))**j*S**(degree-j)
        return out

    def check(self,logs,name,reduce=True):
        assert all(type(v) in (int,F) for v in self.terms.values())
        out=self.reduced() if reduce else self
        assert not out.terms,(name,next(iter(out.terms.items())))
        logs.append(dict(test=name,terms=len(self.terms),remaining=len(out.terms)))


g,u,d=(Poly({t:1}) for t in ((1,0,0),(0,1,0),(0,0,1)))
z=d*d
r=1-z
S=(g+1)*u*u+u+1
V=(g+2)*u**3+3*u*u+3*u+1
h=g+1
W=g*g-z
K=g*g+z+2*g*z
Z=K+2*g*r*(1+u)-z*r*u*u
a=K+z*r*u*(u+2)
bu=K*u*u-2*r*g*u+r
# T times q,n,P,J. Here T is a denominator, not the matrix or the factor T in lead.py.
T=W*Z
q=a*W
n=W-2*z*h*u-z*r*u*u
P=g*Z+a
J=h*P-T+n*r


def check_parameters(logs):
    N=g*u*u*(u+1)**2+(g*u-1)*S
    R=g*g*u**3+2*g*(u**3+u**2+u)-u**2-u-1
    (n*V-Z*(u**2+u+1-g*u**3)).check(logs,"beta")
    ((1-z*u**4)*S-(g*u*u+1)*(1+u+u**2-g*u**3)).check(logs,"theta")
    (J*(g*u*u+1)*V-2*u*T*(u+1)**2*S).check(logs,"D")
    (bu*N-(a*u*u+bu)*(g*u-1)*S).check(logs,"omega")
    # W*T times derivatives at constant q,n. Rp is multiplied by u^2 as well.
    Pg=T-2*g*P
    Dg=r*(-T-Pg)
    Jg=W*P+h*Pg
    Yg=z*Jg+r*(W*P+g*Pg+W*n)
    L=-2*W*n*(g+z)-2*z*u*Jg+z*u*u*Dg
    Rp=2*W*n*(g+z)*u*u-2*u*Yg-Dg
    H=bu*L+a*Rp
    (H*h*(g*u*u+1)*N-4*(u+1)*(g*u-1)*R*W*T*(a*u*u+bu)).check(logs,"H")
    # Identity for A / H, using stated H and A=z*u*J/T.
    (2*V*z*u*J*h*(g*u*u+1)*N-
     4*T*(u+1)*(g*u-1)*g*u**2*h*(u+1)*N).check(logs,"A/H")


def cubic(a1,a2,x,y):
    """T * 24 u^3 times the cubic. x,y are signed coordinates."""
    t=g+d
    j1,j2=t*a1*x*x/2,t*a2*y*y/2
    H1=J*j1+(q-T)*(1-a1)*x*x/2
    H2=J*j2+(q-T)*(1-a2)*y*y/2
    Z3=(H1-H2)*u*d*(x-y)/4-u**2*d**3*J*(x-y)**2*(x+y)/16
    F3=(q/2-d*T/6)*(a1*x**3+a2*y**3)/2
    A3=F3+n*(1+d)*t*(j1*y+j2*x)/2-Z3
    B2=(d*(q*(x*x+y*y)/2-H1-H2)
        -r*((P+n*(1-d))*t-T)*(a1*x*x+a2*y*y)/2+n*d*(g*g+z+2*g)*x*y)
    C1=-J*d*(x+y)
    return (24*u**3*A3+6*u**2*(x+y)*B2+3*u*(x+y)**2*C1/2+d*T*(x+y)**3)


def mixed(x,y):
    return ((u+1)**3*(3*u-1)*x**3+3*(u*u-1)**2*x*x*y
            +3*(u**4-1)*x*y*y+(3*u**4+1)*y**3)


def check_cubic(logs):
    # Homogeneous degree 3 in x,y. Four distinct ratios give the polynomial.
    x=1
    for y in range(4):
        outer=(x+y)*((x+y)**2+3*u**4*(x-y)**2)
        inner=(1+u)**2*(x+y)*((2*u-1)*(x+y)**2+3*u**2*(x-y)**2)
        for i,j,rhs in [(0,0,outer),(1,1,inner),(1,0,mixed(x,y)),(0,1,mixed(y,x))]:
            val=cubic(i,j,(-1)**i*x,(-1)**j*y)
            (val-d*T*rhs).check(logs,f"cubic {i}{j} 1:{y}")
        for case,(v1,v2) in enumerate((
            (mixed(1+y,1), (u+1)**3*(3*u-1)*y**3+12*u**2*(u+1)**2*y**2
                           +6*u**2*(u+1)*(3*u+1)*y+4*u**3*(3*u+2)),
            (mixed(1,1+y), (3*u**4+1)*y**3+12*u**4*y*y
                           +6*u**2*(3*u**2-1)*y+4*u**3*(3*u+2)))):
            (v1-v2).check(logs,f"mixed quadrant {case} 1:{y}",False)


def bound(logs):
    v=2+3*z/2
    w=v*v-z
    m=3*v**3*(r+z/3)-2*r*z
    t=v**4*(w**2*(9*v**6-m*m)-36*v**6*z*(v+1)*(v+z))
    c=[49152,4177920,19303424,38970368,42886976,26055936,6458400,
       -1935252,-1936224,-557685,-59049]
    assert min(c[:6])>0 and sum(c[6:])>0 and max(c[7:])<0
    (4096*t-z*z*(3*z+4)**4*sum(y*z**i for i,y in enumerate(c))).check(logs,"u>1/2",False)


def run():
    logs=[]
    bound(logs)
    check_parameters(logs)
    check_cubic(logs)
    return logs


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    logs=run()
    content=json.dumps(logs,indent=2)+"\n"
    path=here/"cubic.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content
    print(len(logs),"symbolic polynomial identities")
