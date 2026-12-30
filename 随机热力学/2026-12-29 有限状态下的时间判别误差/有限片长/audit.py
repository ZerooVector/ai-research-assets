"""Independent validation of the machine parameters and of every retained step."""
from fractions import Fraction as R
from pathlib import Path
from math import factorial
from collections import defaultdict
import json,sys
from common import emit,shown

ROOT=Path(__file__).resolve().parent
Z=10**108


def up(x):
    return -((-x)//1)


def ec(x):
    # Bound exp(x) from (1+x/2^156)^(2^156) and (1-x/2^156)^(-2^156).
    assert 0<=x<8
    a=(1+x/(2**156))*Z//1
    b=up(Z/(1-x/(2**156)))
    for _ in range(156):
        a=a*a//Z;b=(b*b+Z-1)//Z
    return a,b


def recheck(d,r):
    n=d["n"];s=d["score"];j=d["current"];w=d["weight"];m=r["machine"]
    N=r["probability_denominator"];mean=R(r["rate"])
    assert R(d["scale"])*4==mean==R(21,5) and n==r["n"]
    if n==4:
        pairs=[(0,1),(0,2),(1,2),(1,3),(2,3),(3,0)]
    else:
        pairs=sorted(((i,k) for i in range(n) for k in range(n)
                      if 0<(k-i)%n<=n//2),key=lambda u:(u[0],(u[1]-u[0])%n))
    assert len(pairs)==len(s)==len(set(map(frozenset,pairs)))
    for i in range(n):
        assert sum(c*((a==i)-(b==i)) for (a,b),c in zip(pairs,j))==0

    def bracket(alpha):
        weights=[];ta,tb=ec(R(2))
        lo=sum(a*b for a,b in zip(s,j))*alpha
        cost_l=lo*(tb+Z)/(tb-Z);cost_h=lo*(ta+Z)/(ta-Z)
        for rate,steps in zip(j,s):
            el,eh=ec(2*steps*alpha)
            f=rate*Z*Z//(eh-Z);g=(rate*Z*Z+el-Z-1)//(el-Z)
            weights.append((rate*Z+f,rate*Z+g,f,g))
            cost_l-=R(rate*Z+2*g,Z)
            cost_h-=R(rate*Z+2*f,Z)
        return cost_l,cost_h,weights

    a,b=[R(x)/max(s) for x in m["alpha_top"]]
    assert 0<a<b and R(m["unit"][0])<=a<b<=R(m["unit"][1])
    l,hi,r1=bracket(a);lo,h,r2=bracket(b)
    assert hi<0<lo
    lower=[[0]*n for _ in j[:n]];upper=[[0]*n for _ in j[:n]]
    marks=[[0]*n for _ in j[:n]]
    for (i,k),u,v,t in zip(pairs,r2,r1,s):
        lower[i][k],lower[k][i]=u[0],u[2]
        upper[i][k],upper[k][i]=v[1],v[3]
        marks[i][k]=t;marks[k][i]=-t
    l=list(map(sum,lower));h=list(map(sum,upper))
    L=sum(i*b for i,b in zip(l,w));H=sum(i*b for i,b in zip(h,w))
    for i in range(n):
        p1,p2=R(l[i]*w[i],H),R(h[i]*w[i],L)
        assert R(m["mass"][i][0])<=p1<=p2<=R(m["mass"][i][1])
        assert R(m["p_floor"][i],N)<=p1
        assert R(m["escape"][i][0])<=4*R(L,sum(h)*w[i])<=4*R(H,sum(l)*w[i])<=R(m["escape"][i][1])
        for k in range(n):
            z=4*R(lower[i][k],sum(h))/mean/p2 if i!=k else 1-4*R(H,sum(l)*w[i])/mean
            assert R(m["T_floor"][i][k],N)<=z
    return marks,N,mean


def columns(marks,r):
    # Separate score dictionary per terminal point. No tree, bit slots or projection.
    n=len(marks);m=r["machine"];N=r["probability_denominator"]
    state=[{0:p} for p in m["p_floor"]]
    maxloss=0;peak=0;rows=[]
    for expected in r["rows"]:
        k=len(rows);a=b=c=0
        for d in state:
            for z,w in d.items():
                if z<0:a+=w
                elif z==0:b+=w
                else:c+=w
        loss=N-a-b-c
        assert k==expected[0] and loss>=0
        # Chord projection rounds down before combining equal total scores.
        assert a>=expected[1] and b>=expected[2] and c>=expected[3]
        assert sum(expected[1:])==N
        if n>4:assert [a,b,c]==expected[1:4]
        peak=max(peak,sum(map(len,state)))
        maxloss=max(maxloss,loss)
        rows.append((a,b,c))
        if k+1==len(r["rows"]):break
        blocks=[defaultdict(int) for _ in range(n)]
        for d,lab,transition in zip(state,marks,m["T_floor"]):
            for dst,t,q in zip(blocks,lab,transition):
                for z,w in d.items():
                    dst[z+t]+=w*q
        state=[{z:w//N for z,w in d.items() if w>=N} for d in blocks]
    return rows,peak,maxloss


def check():
    result=[]
    for d,r in zip(json.loads((ROOT/"designs.json").read_bytes()),json.loads((ROOT/"movies.json").read_bytes()),strict=True):
        marks,N,mean=recheck(d,r)
        rows,peak,lost=columns(marks,r)
        assert len(rows)==d["cut"]+1
        # Recompute with opposite signs as a complementary probability bound.
        e,f=ec(mean)
        lo=R(0);hi=R(1)
        for k,(a,b,c) in enumerate(rows):
            q=mean**k*Z/(f*factorial(k)*N)
            lo+=q*(a+R(b,2))
            hi-=q*(c+R(b,2))
        assert lo<=hi
        l,h=map(R,r["error_percent"])
        assert l<=100*lo<=100*hi<=h
        u,v=map(R,r["B"])
        assert u<=2*lo<=2*hi<=v
        assert v<R(r["anchor_B_lower"])
        res={"n":d["n"],"layers":len(rows),"nonzero_groups_peak":peak,
             "max_missing_units":lost,"error_percent":shown(100*lo,100*hi,17)}
        print(res,flush=True)
        result.append(res)
    assert [a["n"] for a in result]==[4,5,7]
    return result


if __name__=="__main__":
    emit("audit.json",check())
