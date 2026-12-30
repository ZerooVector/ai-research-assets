"""Rational, irreducible examples with every even moment exact through orders 12, 16, 20."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
from slow import d,r,a,b
from mix import solve,logbox,show,bracket
from verify import prod,mv,trans,col

here=Path(__file__).resolve().parent
mu=F(".95")


def principal(k):
    data=json.loads((here/"slow.json").read_bytes())
    row=next(o for o in data["rows"] if o["k"]==k)
    obj=row["selected"]
    M,T=([[F(j) for j in line] for line in obj[n]] for n in ("M","T"))
    pi=list(map(F,obj["pi"]))
    return (pi,T,M,[i//4 for i in range(8)]),F(obj["g"]),F(obj["lambda_"]),F(obj["beta"]),F(row["audit"]["R"])


def helper(g):
    T,M=[[[F(0)]*4 for _ in range(4)] for _ in range(2)]
    for i in range(4):
        chi=2*(i%2)-1
        M[i][3-i]=mu*(1+chi*d)
        T[i][i^1]=mu*(g-chi*d)
        T[i][i]=-mu*(1+g)
    return [F(1,4)]*4,T,M,[0,0,1,1]


def route(j,L,back):
    n=j+1
    T,M=[[[F(0)]*n for _ in range(n)] for _ in range(2)]
    for i in range(n):
        k=(i+1)%n
        block=M if i<j else T
        block[i][k]=L
        block[k][i]=back
        T[i][i]=-L-back
    return [F(1,n)]*n,T,M,[i%2 for i in range(n)]


def observe(block,k,lam,beta):
    pi,T,M,tags=block
    N=len(pi)
    assert min(pi)>0 and sum(pi)==1 and len(tags)==N
    A=[[lam*(i==j)-T[i][j]-beta*M[i][j] for j in range(N)] for i in range(N)]
    Q=[[T[i][j]+M[i][j] for j in range(N)] for i in range(N)]
    assert all(sum(line)==0 for line in Q) and mv(trans(Q),pi)==col(N,0)
    seen={0}
    for _ in range(N):
        seen|={j for i in seen for j in range(N) if Q[i][j]>0}
    assert len(seen)==N
    sigma=[F(0),F(0)]
    for i in range(N):
        for j in range(N):
            assert (M[i][j]==0 if tags[i]==tags[j] else T[i][j]==0)
            if j<i:
                u,v=sorted([pi[i]*Q[i][j],pi[j]*Q[j][i]])
                if v==0:
                    assert u==0
                else:
                    assert u>0
                    for t,U in enumerate(logbox(v/u)):
                        sigma[t]+=(v-u)*U
    y=solve(A,col(N))
    assert min(y)>0
    rev=solve(trans(A),pi)
    mo=[]
    v=col(N)
    for j in range(k+2):
        v=mv(M,v)
        mo.append(prod(pi,v))
    assert sum(rev)==prod(pi,y)
    return dict(A=A,x=[v/t for v,t in zip(rev,pi)],y=y,cost=sigma,mo=mo,
                obs=[F(1),mo[0],prod(pi,y)]+mo[1:k:2])


def run(k,L):
    first,g,lam,beta,ref=principal(k)
    back=L**(-k)
    extra=[F("1.5"),F(4)]
    blocks=[first]+[helper(t) for t in extra]+[route(j,L,back) for j in range(2,k+1,2)]
    rows=[observe(v,k,lam,beta) for v in blocks]
    target=[F(1),F(1),ref]+[r**(j//2) for j in range(2,k+1,2)]
    assert rows[1]["obs"][2]<ref<rows[2]["obs"][2]
    assert rows[0]["obs"][:3]==target[:3]
    assert all(x<y for x,y in zip(rows[0]["obs"][3:],target[3:]))
    w=solve(trans([v["obs"] for v in rows]),target)
    assert min(w)>0 and sum(w)==1
    cost=[prod(w,c) for c in trans([v["cost"] for v in rows])]
    U=[d*z for z in logbox(b*(g+d)/(a*(g-d)))]
    saving=U[0]-cost[1],U[1]-cost[0]
    n=len(rows)
    N=sum(len(v[0])for v in blocks)
    ix=range(n)
    assert N==16+k+k*k//4
    out=dict(k=k,states=N,L=L,reverse=back,helper_g=extra,helper_scale=mu,
             main="slow.json",mean=target[1],integral=ref,even=target[3:],
             weights=[show(t,16) for t in w],U=bracket(*U,25),sigma=bracket(*cost,25),
             saving=bracket(*saving,28),higher=show(prod(w,[v["mo"][k+1] for v in rows])/r**(k//2+1)-1))
    x=[v["x"][0] for v in rows]
    y=[v["y"][0] for v in rows]
    p=[v[0][0]*u for u,v in zip(w,blocks)]
    A=[v["A"] for v in rows]
    z=[solve(B,[F(i==0) for i in range(len(B))]) for B in A]
    assert min(min(v) for v in z)>0
    diag=[v[0] for v in z]
    assert x[1]<x[0]<x[2] and y[1]>y[0] and y[2]>y[0]
    eps=F(1,10000)
    aeff=[eps*t for t in p]
    aeff[0]=p[0]/diag[0]
    w1=[(x[i]-x[1])*aeff[i] for i in ix]
    assert sum(w1)>0
    c=prod(w1,y)/sum(w1)
    aeff[1]=-sum(aeff[i]*(c-y[i]) for i in ix if i!=1)/(c-y[1])
    assert min(aeff)>0
    inc=[aeff[i]*(c-y[i]) for i in ix]
    assert sum(inc)==0 and prod(x,inc)==0
    flux=[]
    for i in ix:
        assert blocks[i][3][0]==0
        base=rows[i]["y"]
        Y=[t+u*inc[i]/p[i] for t,u in zip(base,z[i])]
        assert min(Y)>0
        if i==0:
            assert Y[0]==c
        else:
            assert p[i]>aeff[i]*diag[i]
            f=aeff[i]*p[i]/(p[i]-aeff[i]*diag[i])
            assert f>0 and f*(c-Y[0])==inc[i]
            flux.append(f)
        # Check the actual connected equations row by row, after multiplying
        # each tilted generator row by the new stationary probability.
        assert mv(A[i],Y)==[1+inc[i]/p[i]]+col(len(base)-1)
        assert w[i]*(prod(blocks[i][0],Y)-rows[i]["obs"][2])==x[i]*inc[i]
    assert len(flux)==n-1
    out.update(eps=eps,star_edges=len(flux),center=show(c,22),
               balanced_flow=[show(v,14) for v in flux],
               strict_saving=saving[0]>0)
    return out


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    rows=[]
    for k in [12,16,20]:
        for L in [10,100,1000]:
            row=run(k,F(L))
            assert row["strict_saving"]==(L>=100)
            assert F(row["saving"][1])<0 if L==10 else F(row["saving"][0])>0
            rows.append(row)
            print(k,L,row["states"],row["saving"],flush=True)
    content=json.dumps(rows,indent=2,default=str)+"\n"
    path=here/"repair.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content
