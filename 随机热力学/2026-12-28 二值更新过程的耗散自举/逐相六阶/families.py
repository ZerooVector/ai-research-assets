"""Exact example families for single-interior-point improvements."""
from fractions import Fraction as Q
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"六阶极限"))
from physical import (row,mm,tr,add,scale,unit,outer,dot,verify,verifyv,zero,
                      normsq,normalize,vector,matrix,it,K,L)
import bimodal


def emit(name,value):
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Run without -O or extra arguments.")
    p=ROOT/name
    s=json.dumps(value,indent=2,ensure_ascii=False,default=str)+"\n"
    if sys.argv[1:]:p.write_text(s,encoding="utf8",newline="\n")
    assert p.read_text(encoding="utf8")==s
    print(name,len(s.encode("utf8")),"bytes checked",flush=True)


def inverse(A):
    n=len(A)
    a=[r+r0 for r,r0 in zip(A,unit(n))]
    for k in range(n):
        piv=a[k][k]
        assert piv.lo>0
        a[k]=[t/piv for t in a[k]]
        for i in range(n):
            if i!=k:a[i]=[u-a[i][k]*v for u,v in zip(a[i],a[k])]
    M=[r[n:] for r in a]
    verify(mm(M,A),unit(n))
    return M


def diag(A,c):
    return [r+[it(0)] for r in A]+[[it(0)]*len(A)+[it(c)]]


def plus(*args):
    return [sum(t) for t in zip(*args,strict=True)]


def mul(x,t):
    return [a*t for a in x]


def fields(h):
    a,b=h
    r=[(u+v)/2 for u,v in zip(a,b)]
    x=[(v-u)/(v+u) for u,v in zip(a,b)]
    v=[p*(1-y*y) for p,y in zip(r,x)]
    y=[p*t for p,t in zip(v,x)]
    return r,x,v,y


def metric(A,h,J):
    r,x,V,Y=fields(h)
    return K*dot(V,row(J,Y))-L*dot(V,row(inverse(A),V))


def projectors(n):
    I=unit(n)
    if n==1:return [I]
    if n==2:
        P=scale(outer([it(1),it(2)],[it(1),it(2)]),it(1)/5)
        return [P,add(I,P,-1)]
    assert n==4
    v=[it(1)]*4;w=list(map(it,[1,-1,1,-1]))
    P=scale(outer(v,v),it(1)/4)
    R=scale(outer(w,w),it(1)/4)
    return [P,add(add(I,P,-1),R,-1),R]


def graph(name):
    if name=="single":
        X=[".7"];D=".4";H=[[1]]
    elif name=="twins":
        X=["-.6",".6"];D=".4";H=[[1,0],[0,1]]
    elif name=="series":
        X=["-2/3","1/3"];D=".2";H=[[4,-1],[-1,Q(5,2)]]
    elif name in ("cycle","equal","sparse"):
        X={"cycle":["-.6","0",".2",".8"],
           "equal":["-.75","-.75",".65",".65"],
           "sparse":["-.6","0",".2",".8"]}[name]
        H=[[12 if i==j else -int((i-j)%2==1) for j in range(4)] for i in range(4)]
        if name=="cycle":
            for i in range(4):H[i][i]=13
        D=".125"
    else:raise KeyError(name)
    X=list(map(Q,X));D=Q(D);n=len(X)
    H=[list(map(Q,r)) for r in H]
    R=3/dot([1-x for x in X],row(H,[1+x for x in X]))
    H=[[t*R for t in z] for z in H]
    old=[[D*(1+sign*x) for x in X] for sign in (-1,1)]
    Am=[[z/D**2 for z in r] for r in H]
    f0=[row(Am,r) for r in old]
    assert min(f0[0]+f0[1])>=0 and dot(old[0],f0[1])==3
    data={"case":name,"sqrt_d":D,"x":X,"A":Am,"h":old,"f":f0}
    e=[(i,j,-H[i][j]) for i in range(n) for j in range(i+1,n) if H[i][j]<0]
    for r in range(2):
        e+=[(i,n+r,D*f0[r][i]/2) for i in range(n) if f0[r][i]>0]
    data["edges"]=e
    A=[[it(t) for t in r] for r in Am]
    h=[list(map(it,v)) for v in old]
    P=[unit(n)] if name=="twins" else projectors(n)
    _,_,V,Y=fields(h)
    J=unit(n);limit=it(0);desc=[]
    for p in P:
        verify(mm(p,p),p)
        dim=sum(p[i][i] for i in range(n))
        lam=sum(mm(p,A)[i][i] for i in range(n))/dim
        verify(mm(A,p),scale(p,lam));assert lam.lo>0
        c,b=row(p,V),row(p,Y)
        if normsq(c).lo<=0 or normsq(b).lo<=0:
            # Exact vanishing is only used for the alternating component of "equal".
            assert name=="equal"
            for z in c+b:zero(z)
            desc.append([dim.pair(),lam.pair(),"zero"])
            continue
        limit+=(normsq(c)*normsq(b)).sqrt()
        u=plus(normalize(c),mul(normalize(b),-1))
        if normsq(u).lo>0:J=add(J,outer(u,u),-2/normsq(u))
        else:
            # Proportionality follows from rank one or the equal pair symmetry.
            assert dim.hi<it("1.5").lo or name=="equal"
            assert dot(c,b).lo>0
        if dim.lo>it("1.5").hi and name!="equal":
            zero(dot(c,b))
        desc.append([dim.pair(),lam.pair(),dot(c,b).pair()])
    verify(mm(J,J),unit(n));verify(mm(J,A),mm(A,J))
    zero(dot(V,row(J,Y))-limit)
    T=metric(A,h,J);assert T.lo>0
    data.update(old_T=T.pair(34),old_J=matrix(J),eigenspaces=desc)
    return data,A,h,J


CASES=["single","series","twins","equal","cycle","sparse"]
