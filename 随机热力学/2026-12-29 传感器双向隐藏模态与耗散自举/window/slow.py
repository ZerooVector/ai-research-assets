"""Rational eight-state examples. Two local tests alone are insufficient."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from verify import inv,prod,col,mv,trans,cost_pairs,log_bounds,pretty
from critical_orders import I,params,view,pos
from mix import solve,logbox

d=F(".99")
a,b=1-d,1+d
r=a*b
q=F(".99")
x=F("1.16")
tilt=F(".67")
tests=[
    (12,"3.016139",".005511",".92604"),
    (16,"3.004677",".004918",".93131"),
    (20,"2.998007",".004565",".93440"),
    (32,"2.98828",".004039",".93895"),
    (50,"2.982597",".003727",".94163"),
    (64,"2.980418",".003606",".94266")
]


def local(k,g,n,L):
    z,_,W,h,X,_=params(I(d),I(g))
    P=(g+q)/W
    D=1+r*(X-P-n)
    J=h*P-1+n*r
    Y=z*J+r*(g*P-1+n*(g-z))
    A=z*J**2/D
    H=g*g+z+2*g*z
    rm=(q-n*H-A)/A
    rp=(q+n*H-Y**2/(2-D))/A
    pos(D,2-D,J,A,rm,rp-F(1,k-1))
    p=x/(2*k)
    m=(1-(1-2*p)**k)/2
    coeff=(1-p)*rm+p*(rp+(2-D)/D*(tilt*L-Y/(2-D))**2/(J*d/D)**2)
    coeff+=((L-J*d/D)/(J*d/D))**2*(1-p)
    coeff-=m*(1-tilt**2)/k*(L/(J*d/D))**2
    pos(-coeff)
    return dict(Rminus_over_A=view(rm,13),Rplus_over_A=view(rp,13),
                old_threshold=pretty(F(1,k-1),F(1,k-1),13),
                predicted_saving_over_tau_A_rho2=view(-coeff,12),A=view(A,14))


def lower_root(u,k):
    grid=10**38
    lo,hi=grid,2*grid
    assert 1<u<2**k
    while hi>lo+1:
        m=(lo+hi)//2
        if m**k<=u*grid**k:
            lo=m
        else:
            hi=m
    assert F(lo,grid)**k<=u<F(hi,grid)**k
    return F(lo-1,grid)


def build(k,g,n,L,rho,tau,symmetric=False):
    h,f,t=1+g,g-d,g+d
    W=f*t
    beta=n*W
    lam=q-1
    B=(2*h+lam)/(1-beta)
    K=2*h-r+beta*r+lam*B
    assert 0<=beta<1 and K>0
    # Each sign has its old low and high vertices 0,1 and two new vertices 2,3.
    # Site i in the new pair has a label v equal to +1,-1. Side 0 is low.
    A=1+L*rho/2
    B1=1+tilt*L*rho
    norm=(A*A+A**-2)/2
    bb=(B1+1/B1)/2
    u=x/(2*k)
    assert 1<bb<norm
    T=[[F(0)]*8 for _ in range(8)]
    M=[[F(0)]*8 for _ in range(8)]
    ps=[[None,None]+[tau*A**(-2*s*v)/(2*norm) for v in [1,-1]] for s in [-1,1]]
    for side,s in enumerate([-1,1]):
        for i,v in enumerate([1,-1]):
            for j,w in enumerate([1,-1]):
                m=(1-u if i==j else u)
                M[4*side+i+2][4*(1-side)+j+2]=(1+s*d)*m*A**(s*(v+w))*B1**((v-w)//2)
    def new_rate(side):
        return sum(ps[side][i]*sum(M[4*side+i]) for i in [2,3])
    def deficit(j):
        return (1-bb/norm)*(1-(1-2*u)**j)/2
    old_product=r*lower_root(1+tau*deficit(k)/(1-tau),k//2)
    left,right=1-new_rate(0),1-new_rate(1)
    p0,p1=((1-tau)/2,)*2 if symmetric else (F(1,2)-tau,F(1,2))
    high=(left-a*p0)/p1
    t1=(right-(1-tau)*old_product/high)/(old_product/a-old_product/high)
    ps[0][:2]=[p0,p1]
    ps[1][:2]=[1-tau-t1,t1]
    M[0][5],M[1][4]=a,high
    M[5][0],M[4][1]=old_product/a,old_product/high
    pi=[p/2 for row in ps for p in row]
    assert min(pi)>0 and sum(pi)==1
    incoming=mv(trans(M),pi)
    assert sum(incoming[:4])==sum(incoming[4:])==F(1,2)
    X=[None]*8
    for side,s in enumerate([-1,1]):
        i=4*side
        for j,v in enumerate([1,-1]):
            X[i+j+2]=(a+t*v*rho if side==0 else b+f*v*rho)
        p0,p1=pi[i:i+2]
        j0,j1=incoming[i:i+2]
        rhs=[B0/2-prod(p[i+2:i+4],X[i+2:i+4]) for p,B0 in [(pi,F(1)),(incoming,r)]]
        X[i:i+2]=solve([[p0,p1],[j0,j1]],rhs)
    for side in [0,1]:
        idx=sorted(range(4*side,4*side+4),key=X.__getitem__)
        net=prev=F(0)
        for i,j in zip(idx,idx[1:]):
            dx=X[j]-X[i]
            assert dx>0
            drift=2*h-r+beta*r+lam*X[i]+sum(M[i])*(X[i]-2*h-lam)-beta*prod(M[i],X)
            net+=incoming[i]-pi[i]*sum(M[i])
            ff=(prev+pi[i]*drift)/dx
            rr=ff-net
            assert min(ff,rr)>0
            T[i][j],T[j][i]=ff/pi[i],rr/pi[j]
            prev=rr*dx
    for i in range(8):
        T[i][i]=-sum(T[i])-sum(M[i])
    return dict(k=k,d=d,g=g,n=n,lambda_=lam,beta=beta,tau=tau,rho=rho,L=L,tilt=tilt,
                x=x,B=B,K=K,X=X,pi=pi,T=T,M=M,ratio=old_product/r,deficit_scale=1-bb/norm)


def verify(obj):
    k,g,n,lam,beta,tau,B,K=map(obj.get,("k","g","n","lambda_","beta","tau","B","K"))
    X,pi,T,M=map(obj.get,("X","pi","T","M"))
    Q=[[t+u for t,u in zip(a,b)] for a,b in zip(T,M)]
    pairs=[]
    for i in range(8):
        assert sum(Q[i])==sum(pi[j]*Q[j][i] for j in range(8))==0
        for j in range(8):
            assert M[i][j]>=0 and (i//4!=j//4 or M[i][j]==0)
            assert i//4==j//4 or T[i][j]==0
            if i>j:
                assert min(Q[i][j],Q[j][i])>=0 and bool(Q[i][j])==bool(Q[j][i])
                if Q[i][j]:
                    pairs.append((pi[i]*Q[i][j],pi[j]*Q[j][i]))
    seen={0}
    for _ in range(7):
        seen|={j for i in seen for j in range(8) if Q[i][j]>0}
    assert len(seen)==8
    A=[[(i==j)*lam-T[i][j]-beta*M[i][j] for j in range(8)] for i in range(8)]
    one=col(8)
    y=mv(inv(A),one)
    assert y==solve(A,one) and min(y)>0 and prod(pi,y)==(B-1)/K
    assert [B-K*z for z in y]==X
    rw=pi
    cw=one
    entries=[]
    Mt=trans(M)
    for j in range(1,k+3):
        rw=mv(Mt,rw)
        cw=mv(M,cw)
        v=prod(pi,cw)
        assert v==sum(rw)
        if j==1: assert v==1
        if j%2: continue
        lamj=(1-x/k)**j
        old=(1-tau)*obj["ratio"]**(j//2)
        new=tau*(1-obj["deficit_scale"]*(1-lamj)/2)
        value=v/r**(j//2)-1
        assert value==new+old-1
        if j<=k: assert value<0
        if j==k+2: assert value>0
        entries.append(pretty(value,value,42))
    cost=[2*z for z in cost_pairs(pairs)]
    ref=[d*v for v in log_bounds(b*(g+d)/(a*(g-d)))]
    diff=ref[0]-cost[1],ref[1]-cost[0]
    check=[d*v for v in logbox(b*(g+d)/(a*(g-d)))]
    for f,h in pairs:
        u,v=logbox(max(f,h)/min(f,h))
        check[0]-=abs(f-h)*v
        check[1]-=abs(f-h)*u
    assert diff[0]<check[0]<=check[1]<diff[1]
    return dict(R=prod(pi,y),U=pretty(*ref,28),sigma=pretty(*cost,28),saving=pretty(*diff,31),audit=pretty(*check,39),
                max_exit=pretty(max(-Q[i][i] for i in range(8)),max(-Q[i][i] for i in range(8)),5),
                relative_defects=entries)


def group(k,g,n,L):
    record=local(k,g,n,L)
    def trial(rho,tau,symmetric):
        obj=build(k,g,n,L,rho,tau,symmetric)
        ans=verify(obj)
        lo,hi=map(F,ans["audit"])
        flo,fhi=map(F,record["A"])
        H=[t/(tau*rho*rho*norm) for t in (lo,hi) for norm in (flo,fhi)]
        return dict(rho=rho,tau=tau,symmetric=symmetric,saving=ans["audit"],
                    scaled=pretty(min(H),max(H),11)),obj,ans
    controls=[]
    for i in (3,4,5):
        rho=F(1,10**i)
        for tau in [rho**2,rho**3,rho**4,rho**2/10000]:
            if any(t["rho"]==rho and t["tau"]==tau for t in controls):
                continue
            row,_,_=trial(rho,tau,True)
            controls.append(row)
            if tau==rho**2: assert F(row["saving"][1])<0
    rows=[]
    best=None
    for i in (100,50,25,15,10,5,2,1):
        rho=F(i,100000)
        for tau in [F(1,10),F(1,4)]:
            row,obj,ans=trial(rho,tau,False)
            if best is None or F(row["saving"][0])>best:
                best=F(row["saving"][0])
                result=dict(selected=obj,audit=ans)
            rows.append(row)
    assert best>0 and F(rows[0]["saving"][1])<0<F(rows[-1]["saving"][0])
    return dict(k=k,g=g,n=n,L=L,local=record,controls=controls,scan=rows,**result)


def main():
    doc=[]
    for k,g,n,L in tests:
        row=group(k,F(g),F(n),F(L))
        print(k,row["local"]["predicted_saving_over_tau_A_rho2"],
              row["selected"]["rho"],row["selected"]["tau"],row["audit"]["audit"],flush=True)
        doc.append(row)
    content=json.dumps(dict(d=d,q=q,x=x,tilt=tilt,root_grid=10**38,rows=doc),
                       indent=2,default=str)+"\n"
    path=here/"slow.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    main()
