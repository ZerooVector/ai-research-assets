"""Direct matrix tests using Decimal, independent of interval quadrature."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
import csv
from itertools import product

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from visible_check import build

if not __debug__:
    raise RuntimeError("do not use -O")
getcontext().prec=75
d=D('.6')
s=D('.8')
r=s*s
g=D('2.4')
z=d*d
a=1-d
b=1+d
h=g+1
W=g*g-z
t=g+d
f=g-d
one=D(1)
zero=D(0)
err=0
count=0


def field(x):
    q=Q(x)
    return D(q.numerator)/D(q.denominator)


def at(v):
    return ((1+v)/(1-v)).ln()/2


def weight():
    lo,hi=D(2),D(3)
    for _ in range(240):
        G=(lo+hi)/2
        w=G*G-z
        m=r*((at(d)+at(d/G))/d-G/w)
        if m*m+4*z*(G+1)*(G+z)/w**2>1:lo=G
        else:hi=G
    u=2*(G+z)/(w*(1+m))
    Z0=G*G+2*G*u*r+2*G+z-u*u*z*r
    q=(G**2+z+2*G*z+z*r*u*(u+2))/Z0+D(".52")*(g-G)
    n=(w-2*z*u*(G+1)-z*r*u*u)/(w*Z0)-D(".052")*(g-G)
    return q,n


q,n=weight()
beta=n*W
lam=q-1
B=(2*h+lam)/(1-beta)
K=2*h-r+beta*r+lam*B
L=(B-b)/f
X0=(at(d)+at(d/g))/d
P=(g+q)/W
J=h*P-1+n*r
base=1+r*(X0-P-n)
U=2*z*X0
Rc=(B-1)/K
KSc=K*K/W
Ac=K*((1+L)/f+(P+n*h)/(1-beta))
mc=base+J*d*L+lam*L**2/2
Mc=base-z*J**2/(2*lam)


def eq(x,y):
    global count,err
    count+=1
    gap=abs(x-y)/(1+abs(x)+abs(y))
    assert gap<D("1e-57"),(x,y,gap)
    err=max(err,gap)


def ge(x,y):
    global count
    count+=1
    assert x+D('1e-55')*(1+abs(x)+abs(y))>=y, (x,y)


def member(x,lo,hi):
    global count
    count+=1
    assert D(lo)<=x<=D(hi),(x,lo,hi)


def dot(x,y):
    return sum((u*v for u,v in zip(x,y,strict=True)),zero)


def mv(A,x):
    return [dot(row,x) for row in A]


def tr(A):
    return list(map(list,zip(*A)))


def mm(A,B):
    B=tr(B)
    return [[dot(x,y) for y in B] for x in A]


def scaled(A,s):
    return [[v*s for v in row] for row in A]


def add(A,B):
    return [[u+v for u,v in zip(a,b)] for a,b in zip(A,B)]


def identity(n):
    return [[D(i==j) for j in range(n)] for i in range(n)]


def solve(A,v):
    n=len(v)
    a=[u+[t] for u,t in zip(A,v)]
    for i in range(n):
        k=max(range(i,n),key=lambda j:abs(a[j][i]))
        a[k],a[i]=a[i],a[k]
        a[i]=[u/a[i][i] for u in a[i]]
        for j in range(n):
            if j!=i:
                a[j]=[x-a[j][i]*y for x,y in zip(a[j],a[i])]
    return [u[-1] for u in a]


def evol(A,t):
    # Evaluate e^(At) and its time average by separate series.
    n=len(A)
    scale=one
    while max(sum(map(abs,v)) for v in A)*t/scale>D('.2'):
        scale*=2
    C=scaled(A,t/scale)
    a=b=p=identity(n)
    for k in range(1,64):
        p=scaled(mm(p,C),one/k)
        a=add(a,p)
        b=add(b,scaled(p,one/(k+1)))
    while scale>1:
        b=scaled(add(b,mm(a,b)),D('.5'))
        a=mm(a,a)
        scale/=2
    return a,b


def inputs():
    for i,rho,step in [(1,0,0),(2,Q(1,2),Q(1,1000)),(3,Q(9,10),Q(1,1000))]:
        (T,M,p),_=build(Q(rho),Q(step),Q('2.4'))
        A=[[field(T[u//4][u%4][v%4]) if u//4==v//4 else zero for v in range(8)] for u in range(8)]
        B=[[field(M[u//4][u%4][v%4]) if u//4!=v//4 else zero for v in range(8)] for u in range(8)]
        yield 'law'+str(i),[field(x)/2 for row in p for x in row],A,B
    # A non-ergodic chain. A low-rate pair makes the infinite tilt divergent.
    T=identity(4)
    M=scaled(T,zero)
    for i in range(4):
        T[i][i]=-D('.1') if i<2 else -D('1.9')
        M[i][i^1]=-T[i][i]
    assert -lam>(1-beta)/10
    yield 'infinite',[D('.25')]*4,T,M
    # A driven 6-ring with two hidden edges. Directed rates asymmetric.
    for j in (1,20,2000):
        T=scaled(identity(6),zero)
        M=scaled(identity(6),zero)
        p=[D(x)/21 for x in [1,2,3,4,5,6]]
        for i in range(6):
            k=(i+1)%6
            hidden=(i in (1,4))
            H=T if hidden else M
            flow=D(j) if hidden else D(1)/16
            H[i][k]=(flow+D(1)/8)/p[i]
            H[k][i]=flow/p[k]
        for i in range(6):
            T[i][i]=-sum(T[i])-sum(M[i])
        yield 'ring'+str(j),p,T,M


def bursts(pi,op,ret,k):
    p=mv(op,pi)
    for _ in range(k-1):
        p=mv(op,mv(ret,p))
    return p


def value(X):
    v=max(a-t*L,X)
    center=min(b,max(a,v))
    xi=h-center
    e=(v-center)/xi
    A=(1+e)/xi
    return ((2*h-r+beta*r+lam*v)*A-J*v+2*base+J*(1-g)+lam)/2


def audit(name,p,T,M):
    n=len(p)
    v=[one]*n
    u=mv(M,v)
    rev=[x/y for x,y in zip(mv(tr(M),p),p)]
    eq(dot(u,p),1)
    for j in range(n):
        eq(sum(T[j])+u[j],0)
        eq(dot(tr(T)[j],p)+rev[j]*p[j],0)
    sig=zero
    for i in range(n):
        for j in range(i):
            F,G=p[i]*(T[i][j]+M[i][j]),p[j]*(T[j][i]+M[j][i])
            if F!=G:
                sig+=(F-G)*(F/G).ln()
    A=add(T,add(scaled(M,beta),scaled(identity(n),-lam)))
    o=[w.sqrt() for w in p]
    Dm=[[T[i][i] if i==j else (T[i][j]*T[j][i]).sqrt() for j in range(n)] for i in range(n)]
    V=[[(M[i][j]*M[j][i]).sqrt()/s for j in range(n)] for i in range(n)]
    op=scaled(M,1/s)
    saved={}
    lowx=one*B
    minslack=D('1e55')
    for Tf in (D(0),D(5),D(30)):
        et,H=evol(A,Tf)
        y=mv(et,v)
        X=[B-K*Tf*m for m in mv(H,v)]
        lowx=min(lowx,min(X))
        MX=mv(M,X)
        Y=dot(p,y)
        I=Tf*dot(p,mv(H,v))
        eq(dot(p,MX),r-(lam*(dot(p,X)-1)-K*Y)/(1-beta))
        for i in range(n):
            eq(dot(T[i],X)+u[i]*X[i],2*h-r+beta*r+lam*X[i]+
               (X[i]-2*h-lam)*u[i]-beta*MX[i]-K*y[i])
        if name.startswith("law"):
            data=spec["end_times"][str(Tf)]
            member(Y,*data["Y"])
            member(I,*data["I"])
        C=list(map(value,X))
        for c in C:
            ge(c,mc)
            ge(Mc,c)
        w=[o[i]*C[i].sqrt() for i in range(n)]
        left=dot(w,mv(V,w))
        L0=U-KSc*(I-Rc)-Ac*Y
        ge(sig,L0+2*dot(p,C)-2*left)
        if Tf:
            saved[str(Tf)]=dict(I=format(I,".15g"),Y=format(Y,".15g"))
        for tau in [D(0),D(".01"),D(".05")]:
            _,P=evol(T,tau)
            _,R=evol(Dm,tau)
            for k in (2,3,4,8,24):
                burst=dot(p,bursts(v,op,P,k))
                sym=dot(o,bursts(o,V,R,k))
                ge(burst,sym)
                pr=D(k)/(k-1)
                zz=[o[i]*C[i]**(pr/2) for i in range(n)]
                work=dot(zz,solve(R,zz))
                ge(sym*work**(k-1),left**k)
                dirichlet=-dot(zz,mv(Dm,zz))
                ge(dot(zz,zz)+tau*dirichlet,work)
                if k in (2,4,8):
                    s0=spec['order_constants_at_tau_0p01'][str(k)]['shared']
                    d0,d1=D(s0["D0"][1]),D(s0["D1"][1])
                    hp=Mc**pr
                    ge(hp*(1+sig/4)+d1+K*d0*Y,dirichlet)
                    alpha=(Mc-mc)/(hp-mc**pr)
                    hk=(D(k-1)/k/alpha)**(k-1)/k
                    delta=alpha*hp-Mc
                    estimate=(L0-2*(delta+hk*burst+alpha*tau*(hp+d1+K*d0*Y)))/(1+alpha*tau*hp/2)
                    ge(sig,estimate)
                    minslack=min(minslack,sig-estimate)
    return dict(name=name,sigma=format(sig,'.15g'),lowest_X=format(lowx,'.15g'),
                smallest_gap=format(minslack,'.15g'),values=saved)


def table():
    pi=[D('.5'),D('.5')]
    T=[[-h,t],[f,-h]]
    M=[[zero,a],[b,zero]]
    op=scaled(M,1/s)
    stored=list(csv.DictReader((ROOT/'window.csv').read_text().splitlines()))
    for row in stored:
        k=int(row["k"])
        tau=field(row['tau'])
        _,P=evol(T,tau)
        val=dot(pi,bursts([one,one],op,P,k))
        member(val,row['b_lo'],row['b_hi'])
        if tau:
            lp=((s**k*tau**(k-1))*val).log10()
            member(lp,row["log10P_lo"],row["log10P_hi"])
    for time,rec in spec["end_times"].items():
        t0=D(time)
        U0=add(T,add(scaled(M,beta*beta),scaled(identity(2),-2*lam)))
        a0,_=evol(U0,t0)
        member(dot(pi,mv(a0,[one,one])),*rec["Y2"])
    return len(stored)


def main():
    member(q-1,*spec['lambda_'])
    member(beta,*spec['beta'])
    member(K,*spec['K'])
    member(K/W,*spec['S'])
    member(Ac,*spec['Ycost'])
    tab=table()
    rows=[audit(*w) for w in inputs()]
    assert rows[3]['name']=='infinite' and D(rows[3]['lowest_X'])<a-t*L
    result=dict(precision=getcontext().prec,record_checks=tab,claims=count,
                max_identity_error=format(err,".6g"),chains=rows)
    print(tab, count, result["max_identity_error"],rows[3])
    dest=ROOT/"audit.json"
    raw=json.dumps(result,indent=2)+"\n"
    if sys.argv[1:]==["--write"]:
        dest.write_text(raw,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==raw


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    spec=json.loads((ROOT/"window.json").read_bytes())
    main()
