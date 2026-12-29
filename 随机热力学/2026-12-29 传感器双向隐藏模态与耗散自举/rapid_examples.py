"""Exact six-state networks for the rapid-flip relaxation."""
import json
import sys
from fractions import Fraction as F
from pathlib import Path
from verify import prod, mv, mm, col, diag, inv, log_bounds, pretty, edge_cost

cases=[
 ("2.4",833128639335,556302006939),
 ("2.6",628954080709,459615396455),
 ("2.7",536536430430,431416002194),
 ("2.8",446343184327,409562571438),
 ("2.84",410620522600,402104830970),
 ("2.85",401711641353,400335903838),
 ("2.851",400821173764,400160995106),
 ("2.8519",400019816328,400003881674),
 ("2.85192",400002009064,400000393533)]


def small_log(x):
    assert 1<=x<=2
    u=(x-1)/(x+1)
    n=44
    val=2*sum(u**k/k for k in range(1,2*n,2))
    return val,val+2*u**(2*n+1)/((2*n+1)*(1-u*u))


def log_hi(x):
    assert x>=1
    k=x.numerator.bit_length()-x.denominator.bit_length()
    k-=int(x<2**k)
    m=x/2**k
    scale=10**45
    l,r=small_log(F(2))
    return (k*l+small_log(F(m*scale//1,scale))[0],
            k*r+small_log(F(-((-m*scale)//1),scale))[1])


def improve(pi,A,d,g):
    lo,hi=(d*z for z in log_hi((1+d)*(g+d)/((1-d)*(g-d))))
    for i in range(6):
        for j in range(i):
            p,q=sorted((pi[i]*A[i][j],pi[j]*A[j][i]))
            if q:
                a,b=log_hi(q/p)
                lo-=(q-p)*b
                hi-=(q-p)*a
    return lo,hi


def make(d,g,L,l,tau):
    h=1+g
    s2=1-d*d
    c0=2*h-s2
    U=h-(g*g-d*d)/(h-L)
    # Keep the two rates on each matched pair reciprocal with product s^2.
    p=(1-tau*l)/(1-tau)
    q=(1-tau*s2/l)/(1-tau)
    a=1-d
    b=s2*(p-a)/(s2-q*a)
    if not a<p<b:
        raise ValueError("outer rates")
    i=(1-tau)*(b-p)/(b-a)
    v=[i,tau,1-tau-i]
    u=[a,l,b]
    w=[s2/x for x in u]
    assert min(v)>0 and prod(v,u)==prod(v,w)==1
    pi=[x/2 for x in v+v[::-1]]
    M=[[F(0)]*6 for _ in pi]
    T=[[F(0)]*6 for _ in pi]
    debug=[]
    for offset,y,m,t,r in ((0,L,v,u,w),(3,U,v[::-1],w[::-1],u[::-1])):
        # Both outer waiting positions from <Y> and <rY>.
        den=r[0]-r[2]
        z0=(s2-r[2]-tau*(r[1]-r[2])*y)/den
        Y=[z0/m[0],y,(1-z0-tau*y)/m[2]]
        if not Y[0]<Y[1]<Y[2]:
            raise ValueError("positions")
        assert prod(m,Y)==1 and prod(m,[x*y for x,y in zip(r,Y)])==s2
        # Construct outward rates directly from the endpoint drifts.
        D=[c0+(x-2*h)*t0 for x,t0 in zip(Y,t)]
        left=D[0]/(Y[1]-Y[0])
        right=D[2]/(Y[1]-Y[2])
        back=m[0]*(left+t[0]-r[0])/tau
        forth=m[2]*(right+t[2]-r[2])/tau
        if min(left,right,back,forth)<=0:
            raise ValueError("hidden rates")
        assert D[1]==back*(Y[0]-Y[1])+forth*(Y[2]-Y[1])
        T[offset][offset+1]=left
        T[offset+1][offset]=back
        T[offset+1][offset+2]=forth
        T[offset+2][offset+1]=right
        for j,rate in enumerate(t,offset):
            M[j][5-j]=rate
            T[j][j]=-sum(T[j])-rate
        debug+=Y
    A=[[x+y for x,y in zip(m,t)] for m,t in zip(M,T)]
    assert all(sum(row)==0 for row in A)
    assert not any(prod(pi,c) for c in zip(*A))
    assert mm(M,M)==diag(col(6,s2))
    X=mv(inv(T),col(6,-1))
    assert debug==[2*h-c0*x for x in X]
    assert prod(pi,X)==(2*h-1)/c0
    third=mv(T,mv(T,mv(T,col(6))))
    delta=prod(pi,third)-(c0-2*h*s2)
    costs=list(map(sum,zip(*(edge_cost(pi[i]*A[i][j],pi[j]*A[j][i])
                            for i in range(6) for j in range(i+1,6)))))
    upper=[d*z for z in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    return pi,A,(upper[0]-costs[1],upper[1]-costs[0]),delta


def examine():
    rows=[]
    for gs,L0,l0 in cases:
        d,g=F(3,5),F(gs)
        L,l=F(L0,10**12),F(l0,10**12)
        grid=[]
        witnesses=[]
        for k in range(1,19):
            r=dict(exponent=k)
            grid.append(r)
            try:
                pi,A,v,delta=make(d,g,L,l,F(1,10**k))
            except ValueError as exc:
                r["rejected"]=str(exc)
                continue
            if gs=="2.85192":
                r["earlier_25_terms"]=pretty(*v,35)
                assert v[0]<=0
                better=improve(pi,A,d,g)
                assert v[0]<=better[0]<=better[1]<=v[1]
                v=better
            high=max(-A[i][i] for i in range(6))
            r.update(saving=pretty(*v,35),third_difference=pretty(delta,delta,18),
                     max_exit=pretty(high,high,8))
            if v[0]>0:
                witnesses.append((v[0],k,pi,A,delta))
        if not witnesses:
            print(gs,"not certified",max(float(r["saving"][0]) for r in grid if "saving" in r))
            continue
        _,k,pi,A,delta=max(witnesses)
        assert delta!=0
        r=grid[k-1]
        print(gs,k,r["saving"],r["third_difference"],r["max_exit"][1])
        rows.append(dict(d=str(d),g=gs,L=str(L),rate=str(l),grid=grid,best=k,
                         pi=list(map(str,pi)),Q=[list(map(str,row)) for row in A]))
    assert len(rows)==len(cases)
    return rows


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use without -O. Optional --write.")
    data=examine()
    path=Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(path.read_bytes())
    print(len(data),"six-state witnesses,",sum(len(r["grid"]) for r in data),"steps checked.")
