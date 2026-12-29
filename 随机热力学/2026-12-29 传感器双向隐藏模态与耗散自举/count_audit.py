"""Algebra and physical examples for the count-weighted lower bound."""
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path
import sys
from verify import verify, inv, mv, prod, col, log_bounds, pretty
from visible_check import build
import count_tilt as main
from count_tilt import I, Data, view, exact

if not __debug__:
    raise ValueError("Run without -O.")


def polynomial():
    """Grid identity test after clearing denominators, degrees <= 10 in each variable."""
    count=0
    for g,v,u in product(range(3,14),range(-10,1),range(1,12)):
        r=1-v
        W=g*g-v
        A=g+1
        B=g+v
        K=g*g+v+2*g*v
        E=v*A*u*u-u*W+B
        Z=g*g+2*g*u*r+2*g+v-u*u*v*r
        Qn=K+v*r*u*(u+2)
        Bn=W-2*v*u*A-v*r*u*u
        # q=Qn/Z, n=Bn/(W*Z), m=1-2vAu/W.
        assert (W-v*u*A)*Qn-(K+v*u*r)*Bn==v*u*B*Z
        assert (A+u*r)*Qn+r*(1+u)*Bn==B*Z
        T=B*Z+A*Qn+r*Bn
        D=(2*W-2*v*A*u)*Z-r*(Qn+Bn)
        Y=v*A*Z+B*Qn+r*g*Bn
        assert T-u*D==2*Z*E
        assert u*Y-(2*W*Z-D)==-2*(g-u*v)*r*E
        assert W*Qn-K*Bn-v*u*T==0
        assert u*(W*Qn+K*Bn)-Y==-2*(K+u*v*r)*E
        count+=1
    return count


def rat(x):
    return Q(x.lo+x.hi,2*I.unit)


def weight(g):
    c=Data(I(g))
    return rat(c.q),rat(c.n)


def trial(g,rho,step):
    d=Q(3,5)
    h=1+g
    r=1-d*d
    W=g*g-d*d
    q,n=weight(g)
    l=q-1
    beta=n*W
    b=(2*h+l)/(1-beta)
    k=2*h-r+beta*r+l*b
    assert 0<beta<1 and k>0
    (T,M,p),_=build(rho,step,g)
    law=verify(T,M,p,d,g)
    raw=[[l*int(i==j)-(T[i//4][i%4][j%4] if i//4==j//4 else beta*M[i//4][i%4][j%4])
          for j in range(8)] for i in range(8)]
    R=mv(inv(raw),col(8))
    assert min(R)>0
    X=[b-k*y for y in R]
    for i in [0,1]:
        xi=X[4*i:4*i+4]
        xj=X[4*(1-i):4*(1-i)+4]
        assert prod(p[i],xi)==1 and prod(p[i],R[4*i:4*i+4])==(b-1)/k
        assert prod(p[1-i],mv(M[1-i],xi))==r
        for t,m,row,xx in zip(T[i],M[i],mv(M[i],xj),xi,strict=True):
            assert prod(t,xi)+beta*row==2*h-r+beta*r+l*xx-(2*h+l)*sum(m)
    assert max(X)<b
    if step:
        assert law["fwd"]==law["rev"]==[3,3]
        assert Q(law["sigma"][0])>Q(law["U"][1])
    else:
        assert X==[sum(row) for m in M for row in m]
        assert law["sigma"]==law["U"]
    return dict(g=str(g),step=str(step),rho=str(rho),q=str(q),n=str(n),
                weighted_resolvent=str((b-1)/k),X=list(map(str,X)),law=law)


def lni(x):
    return I(log_bounds(Q(x.lo,I.unit))[0],log_bounds(Q(x.hi,I.unit))[1])


def small(x):
    assert x.lo<=0<=x.hi and max(-x.lo,x.hi)<10**7,view(x,22)
    return max(-x.lo,x.hi)


def scalar(c,k,w):
    """Raw coordinate and its partner. Directly use hidden drift multiplier and potential."""
    d=main.d
    z=main.z
    r=main.r
    a=main.a
    b=main.b
    x0=main.x0
    y0=lni(c.t/c.u)/2
    X=(x0+y0)/d
    B0=1+X-c.P
    l=c.q-1
    alpha=-B0-c.P
    eta=1+c.g*c.P-B0
    offset=2*c.D+c.T*(1-c.g)+l
    zero=alpha+eta+(c.P+c.n*c.h)*r+offset-c.T+c.n*r+2*z*X
    err=small(zero)
    if k==0:
        U=b+c.u*w
        V=a-c.t*w
        m=b
    elif k==1:
        U=b-2*d*w
        V=c.h-c.W/(c.h-U)
        m=U
    else:
        U=a-c.t*w
        V=b+c.u*w
        m=a
    H,F,L,delta,amp,_,_=main.endpoint(c,k,w)
    err=max(err,small(U-b-amp+delta),small(V-a+amp+delta))
    def state(X,Y,m,sg):
        t=c.h-m
        st=(X-m)/t
        A=(1+st)/t
        Z=-lni(t/c.W.sqrt())+st-st**2/2
        qin=alpha+c.P*X-Z
        qout=eta+(X-2*c.h-l)*A+Z
        h2=(2*c.h-r+c.beta*r+l*X)*A-c.T*X+offset
        B=-(qin+qout)/2
        C=(qin-qout)*sg/2
        err=max(small(Y-c.h+c.W*A),small(h2-2*(c.D+H)),
                small(B-B0-c.P*delta+st**2/2),
                small(C-sg*(-c.P*(t-c.W/t)/2+lni(t/c.W.sqrt())+c.E*st)))
        return (X,qin,qout,A,h2/2,C),err
    j,r1=state(U,V,m,1)
    p,r2=state(V,U,c.h-c.W/(c.h-m),-1)
    return (j,p), max(err,r1,r2)

def edges(g):
    c=Data(g)
    d=main.d
    r=main.r
    U=2*d*(main.x0+lni(c.t/c.u)/2)
    saved=[]
    maxerr=0
    for k in range(3):
        for w in ["0","0.02","0.25","0.8","1"]+([] if k==1 else ["2.7","4"]):
            (j,p),err=scalar(c,k,exact(w))
            saved.append((main.endpoint(c,k,exact(w)),j,p))
            maxerr=max(maxerr,err)
    cases=0
    for (i,p,_),(j,_,q) in product(saved,repeat=2):
        A,B,C,_=main.coefficients(c,i,j)
        # For actual visible flows F and K use F+K=1. The c*atanh(c) term cancels.
        for v in [Q(-1,3),Q(-1,9),Q(0),Q(2,7),Q(1)]:
            V=I(v)
            den=1+2*d*V+V**2
            J=d*(1+V**2)+2*V
            R=(den+J)/2
            S=(den-J)/2
            M=(1-V**2)*(p[4]*q[4]).sqrt()
            pos=R*(p[2]+q[1]-c.beta*p[3]*q[0]+c.n*c.h*q[0]+c.n*r)
            neg=S*(q[2]+p[1]-c.beta*q[3]*p[0]+c.n*c.h*p[0]+c.n*r)
            direct=(pos+neg)/2+M+J*(main.x0+2*V)+2*d*V**3/3+main.f*V**4
            poly=A+V*(B+V*(C+V*(main.e+V*main.f)))
            maxerr=max(maxerr,small(direct-poly))
            cases+=1
    L=c.bound
    lo=1-d-c.t*L
    hi=1+d+c.u*L
    maxerr=max(maxerr,small(hi-(2*c.h+c.q-1)/(1-c.beta)),
                     small((1-L)/c.t+c.P+c.n*hi))
    slope=c.T-(c.q-1)*(1-L)/c.t
    K=2*c.h-r+c.beta*r+(c.q-1)*hi
    return dict(g=view(g,18),tests=cases,scale_max_error=maxerr,
                lower_cutoff=view(lo),upper_cutoff=view(hi),tail_slope=view(slope),
                multiplier=view(K*slope),reference=view((hi-1)/K),U=view(U,18))


def weak_signal():
    # At the root for d=2/5 the unaltered symmetric tail has negative weight.
    d=exact("0.4")
    g=I(Q("2.185713612037"),Q("2.185713612039"))
    r=1-d*d
    def m(g):
        return r*((lni((1+d)/(1-d))+lni((g+d)/(g-d)))/(2*d)-g/(g*g-d*d))
    def ctl(t):
        return m(t)**2+4*d*d*(1+t)*(t+d*d)/(t*t-d*d)**2-1
    left=ctl(I.make(g.lo,g.lo))
    right=ctl(I.make(g.hi,g.hi))
    q,n=main.critical(g,d)
    W=g*g-d*d
    P=(g+q)/W
    D=1+m(g)-r*(q/W+n)
    T=(1+g)*P-1+r*n
    ell=1+(g+d)*(P+n*(g+1))/(1-n*W)
    H=D+T*d*ell+(q-1)*ell**2/2
    main.pos(left,-right,-H)
    return dict(g=view(g),q=view(q),n=view(n),threshold=view(ell),tail_H=view(H))


def maincheck():
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("Optional --write to regenerate the table.")
    grid=list(map(Q,["2.385","2.39","2.4","2.5","2.61"]))
    data=dict(degree_grid=polynomial(),failure=weak_signal(),
              edges=list(map(edges,[main.G]+list(map(I,grid)))),
              trials=[trial(g,rho,step) for g in grid for rho in (Q(0),Q(1,2),Q(9,10))
                      for step in (Q(0),Q(1,1000))])
    print(data["degree_grid"],"identity grid nodes,",sum(i["tests"] for i in data["edges"]),
          "edge checks,",len(data["trials"]),"eight-state records")
    print(data["failure"])
    dest=Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(dest.read_bytes())


if __name__=="__main__":
    maincheck()
