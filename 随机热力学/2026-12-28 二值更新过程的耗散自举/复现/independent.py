"""Alternative proof checks for the primary pair. Python standard library.
No imports from the other verification scripts.
"""
if not __debug__:
    raise RuntimeError("Run without -O so that all assertions are checked.")
import json
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
from functools import lru_cache
from itertools import product

root=Path(__file__).resolve().parent
S=10**14
def rn(q):
    return Q(round(q*S),S)

@lru_cache(None)
def ln(q):
    # All arguments here are positive rationals. CPython Decimal.ln
    # rounds to nearest in the active precision. 1e-50 covers both errors.
    assert Q(1,10**25)<q<10**25
    with localcontext() as ctx:
        ctx.prec=66
        return Q((Decimal(q.numerator)/Decimal(q.denominator)).ln())

def sqrt_floor(q):
    assert q>=0
    t=Q(isqrt(q.numerator*S*S//q.denominator),S)
    assert t*t<=q<(t+Q(1,S))**2
    return t

def scalar(U,V,R):
    """Second-order Taylor lower bound on the exact log expression."""
    count=0
    queue=[(Q(0),Q(1))]
    while queue:
        a,b=queue.pop()
        count+=1
        assert b-a>Q(1,2**38)
        if a==0:
            # V*y^2 bounded by min(V,0)*b^2. R is nonnegative.
            if U+min(V,0)*b*b-2*(1-b*b)*(ln(b)+Q(1,10**50))>=0:
                continue
        else:
            x=(a+b)/2
            f=U+V*x*x+2*R*x-2*(1-x*x)*ln(x)
            d=2*V*x+2*R+4*x*ln(x)+2*x-2/x
            # f''=2V+4 ln y+6+2/y^2 decreases on (0,1].
            lower=min(0,2*V+4*ln(b)+6+2/b**2)
            h=(b-a)/2
            if f-abs(d)*h+lower*h*h/2>Q(1,10**45):
                continue
        queue.extend([(a,(a+b)/2),((a+b)/2,b)])
    return count

def dual():
    obj=json.loads((root/"corrected_1280_17.0.json").read_text(),parse_float=Q)
    a=Q(19,21)
    d=20/a
    assert obj["lam"]==17 and obj["n"]==1280
    u,w,c,m,k,D=map(lambda name:rn(obj["values"][name]),"uwcmkD")
    eps=Q(1,10**6)
    rate=-Q(7,20)*(u+w*a+c+k+3*eps+D*(1-a*a))
    assert rate==Q(26687369529407,9843750000000)
    x,A,H,p=[list(map(rn,obj[name])) for name in ("x","A","H","p")]
    x[0]=-d
    x[-1]=(d+a)/17
    assert len(p)==1280 and len(x)==len(A)==len(H)==1281 and D>0
    om=2-sqrt_floor(1-a*a)-Q(1,S)
    assert 0<om<2 and (2-om)**2>=1-a*a
    B=Q(0)
    boxes=0
    for i,P in enumerate(p):
        s=x[i+1]-x[i]
        h0,h1=sorted(H[i:i+2])
        assert 0<h0<=h1<4 and s>0
        slope=(A[i+1]-A[i])/s
        assert slope-((h1-h0)/s)**2/(4*h0)>=P**2/(1-h1/4)
        # Verify both ends of each cell with its own local loss.
        loss=slope*s*s/8
        for j in (i,i+1):
            if j==i+1:
                B+=s*(A[i]-2*P)+s*s*slope/2
            K=A[j]*(17*x[j]-d-a)+m*x[j]+k+eps+om*H[j]-34*loss
            U=B+u+w*x[j]+eps-H[j]/2-loss
            V=A[j]*(x[j]+d)-B+c+eps-H[j]/2-loss
            assert K>=0
            R=sqrt_floor(K*D)
            boxes+=scalar(U,V,R)+scalar(V,U,R)
    return dict(lower=str(rate),taylor_nodes=boxes)

def primal():
    raw=json.loads((root/"new_witness.json").read_text())
    z=[Q(t,raw["scale"]) for t in raw["witnesses"]["692"]]
    a=Q(19,21)
    x=z[:692]
    def complete(v,u):
        mass=1-sum(v)
        left=(mass*x[-1]+sum(i*j for i,j in zip(v,x[1:-1]))-u)/(x[-1]-x[0])
        return [left]+v+[mass-left]
    mu=complete(z[692:1382],0)
    al=complete(z[1382:],a)
    de=[v*(1-a*t) for v,t in zip(mu,x)]
    assert sum(al)==sum(mu)==sum(de)==1 and min(mu+de+al)>0
    assert sum(i*j for i,j in zip(al,x))==a
    # Work backwards from the right endpoint, not forwards.
    out=list(zip(al,de))
    f=b=Q(0)
    for i in range(len(x)-1,0,-1):
        dr=x[i+1]-x[i] if i<len(x)-1 else Q(0)
        f0=(mu[i]*(a+2*x[i]+a*x[i]**2)+dr*f)/(x[i]-x[i-1])
        b0=f0+f-b-al[i]+de[i]
        assert min(f0,b0)>0
        f,b=b0,f0
        out.append((b,f))
    assert f-b==al[0]-de[0]
    assert f*(x[1]-x[0])==mu[0]*(-a-2*x[0]-a*x[0]**2)
    value=sum((i-j)*ln(i/j) for i,j in out)*Q(7,20)
    err=sum(abs(i-j) for i,j in out)*Q(1,10**50)
    assert value+err<Q("2.727409028558")
    return dict(upper_ceil_16=-((-(value+err))*10**16//1),cost_pairs=len(out))

def edges():
    # P,N,L chosen so sqrt(P),sqrt(N),sqrt(L) are rational.
    count=0
    for a,b,u,v,l in product([Q(1,7),Q(1),Q(7)],repeat=5):
        P,N,L=a*a,b*b,l*l
        J=P-N
        E=(P+N)*(u*u+v*v)/2-2*a*b*u*v
        cross=J*(u*u-v*v)/2
        assert (b*l*v-a*l*u)**2/L==E+cross
        # Integrate the algebraic cross term exactly for linear f.
        assert -J*(v-u)/L*(L*(u+v)/2)==cross
        # Check integration by parts for linear A, and p constant.
        A0,A1,p=u,v,l
        dv=L*(A0+A1)/2-2*p*L
        assert 2*p*J*L-(A1-A0)*(P+N)*L/2==L*(P*A0-N*A1)-J*dv
        count+=1
    return count

if __name__=="__main__":
    assert __debug__
    result=dict(edge_identities=edges(),**primal(),**dual())
    print(result)
    (root/"independent.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
