"""Verify a one-state orthogonal extension on original interval inputs."""
import json
import sys
from pathlib import Path
from itertools import combinations
from fractions import Fraction as Q

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"临界六阶"))
from closed_interval import I, iv, UNIT, ZERO, ONE
from scan import FILES


def kernel(x):
    assert UNIT <= x.a <= x.b <= 2*UNIT
    z=(x-1)/(x+1)
    z2=z*z
    a=z
    y=ZERO
    for i in range(43):
        y+=a/(2*i+1)
        a=a*z2
    # discarded terms <= 3*(1/3)^87 < 10^(-36)
    assert 3*UNIT < 3**87
    return 2*y+I(0,1)


LOG2=kernel(iv(2))


def logpoint(z):
    assert z>0
    k=0
    while z<UNIT:
        k-=1
        z*=2
    t=1
    while z>2*UNIT*t:
        k+=1
        t*=2
    return k*LOG2+kernel(I(z,z)/t)


def ln(x):
    return I(logpoint(x.a).a,logpoint(x.b).b)


def pair(p,q):
    assert min(p.a,q.a)>0
    return (p-q)*ln(p/q)


def text(i):
    sign="-" if i<0 else ""
    n=str(abs(i)).zfill(37)
    return sign+n[:-36]+"."+n[-36:]


def save(x):
    if isinstance(x,I):
        return [text(x.a),text(x.b)]
    return [save(t) for t in x]


def trans(A):
    return list(zip(*A))


def mv(A,x):
    return [sum((u*v for u,v in zip(row,x,strict=True)),ZERO) for row in A]


def mm(A,B):
    return trans([mv(A,x) for x in trans(B)])


def zero(x):
    assert x.a<=0<=x.b, x


def extend(n,par):
    O=[[iv(int(i==j)) for j in range(n+1)] for i in range(n+1)]
    steps=[(n,i) for i in range(n)]+list(combinations(range(n),2))
    for (i,j),p in zip(steps,par,strict=True):
        a=iv(p)
        c=(1-a*a)/(1+a*a)
        s=2*a/(1+a*a)
        x,y=O[i],O[j]
        O[i]=[c*u+s*v for u,v in zip(x,y)]
        O[j]=[-s*u+c*v for u,v in zip(x,y)]
    t=iv(2).sqrt()
    x,y=O[1],O[n]
    O[1]=[(u+v)/t for u,v in zip(x,y)]
    O[n]=[(u-v)/t for u,v in zip(x,y)]
    for i,row in enumerate(mm(O,trans(O))):
        for j,t in enumerate(row):
            zero(t-int(i==j))
    return O


def local(row,design,exact=False):
    count,reverse,grid,par,estimate,passed=design
    assert int(row.get("states",4))==count
    assert len(row["mu"])==count-1
    n=min(count-1,4)
    def get(k):
        a=row[k]
        return [iv(*x) for x in (a[::-1] if reverse else a)[:n+1]]
    mu,delta,alpha=map(get,("mu","delta","alpha"))
    if exact:
        assert reverse and n==3
        gen=row["generator"]
        P=[mu[i]*iv(*gen[n-i][n-i-1])*40/21 for i in range(n-1)]
        N=[mu[i+1]*iv(*gen[n-i-1][n-i])*40/21 for i in range(n-1)]
    else:
        P,N=map(get,("N","P") if reverse else ("P","N"))
    outside=len(mu)>n
    last=n if outside else n-1
    c=[ONE]
    for i in range(last):
        c.append(c[i]*(P[i]*mu[i+1]/(N[i]*mu[i])).sqrt())
    b=[u/v for u,v in zip(mu,c)]
    x=[u/v for u,v in zip(delta,b)]
    y=[u/v for u,v in zip(alpha,c)]
    d=[(P[i]*N[i]/(mu[i]*mu[i+1])).sqrt() for i in range(last)]
    for i in range(last):
        zero(b[i]*d[i]*c[i+1]-P[i])
        zero(b[i+1]*d[i]*c[i]-N[i])
    S=[[ZERO]*(n+1) for _ in range(n+1)]
    for i in range(n):
        out=(P[i] if i<last else ZERO)+(N[i-1] if i>0 else ZERO)
        S[i][i]=-(out+delta[i])/mu[i]
        if i>0:
            S[i][i-1]=S[i-1][i]=d[i-1]
    D=iv(par[-2])
    assert D.a>0 and Q(par[-1])==0
    S[n][n]=-D
    O=extend(n,par[:-2])
    newS=mm(mm(O,S),trans(O))
    C,B,X,Y=[mv(O,t[:n]+[ZERO]) for t in (c,b,x,y)]
    assert min(p.a for v in (C,B,X,Y) for p in v)>0
    bridge=[r[n-1]*d[-1] for r in O] if outside else [ZERO]*(n+1)
    if outside:
        assert min(t.a for t in bridge)>0
    for col,v,boundary in [(C,X,c),(B,Y,b)]:
        for i,u in enumerate(mv(newS,col)):
            zero(u+v[i]+(bridge[i]*boundary[n] if outside else 0))
    gain1=sum((c[i]*y[i]-b[i]*x[i])*ln(y[i]/x[i]) for i in range(n))
    gain1-=sum((u*w-v*z)*ln(w/z) for u,v,z,w in zip(C,B,X,Y))
    occ=[u*v for u,v in zip(C,B)]
    ent=[u*v for u,v in zip(C,Y)]
    ext=[u*v for u,v in zip(B,X)]
    all_flows=[]
    gain2=sum(pair(alpha[i],delta[i]) for i in range(n))+sum(pair(P[i],N[i]) for i in range(last))
    gain2-=sum(pair(a,e) for a,e in zip(ent,ext))
    for i,j in combinations(range(n+1),2):
        u,v=B[i]*newS[i][j]*C[j],B[j]*newS[j][i]*C[i]
        gain2-=pair(u,v)
        all_flows.append((i,j,u,v))
    if outside:
        for i,k in enumerate(bridge):
            u,v=B[i]*k*c[n],b[n]*k*C[i]
            gain2-=pair(u,v)
            all_flows.append((i,n+1,u,v))
        zero(sum(row[2] for row in all_flows if row[1]==n+1)-P[n-1])
        zero(sum(row[3] for row in all_flows if row[1]==n+1)-N[n-1])
    for src,dst in [(mu,occ),(delta,ext),(alpha,ent)]:
        zero(sum(dst)-sum(src[:n]))
    for i in range(n+1):
        zero(ent[i]-ext[i]+sum((u-v)*(int(l==i)-int(k==i)) for k,l,u,v in all_flows))
    zero(gain1-gain2)
    assert gain1.a>0 and gain2.a>0,(count,gain1,gain2)
    initial=iv(*(row["clock"] if exact else row.get("rate",row.get("value"))))
    return {"states":count,"new_states":count+1,"reverse":bool(reverse),
            "price":save(initial-gain1*7/20),"saving":save(gain1*7/20),
            "flow_check":save(gain2*7/20),"D":save(D),
            "mu":save(occ),"alpha":save(ent),"delta":save(ext),
            "edges":[[i,j,save(u),save(v)] for i,j,u,v in all_flows]}


def main():
    table=json.loads((ROOT/"parameters.json").read_bytes())
    idx={t[0]:t for t in table}
    results={}
    for f in FILES:
        a=json.loads((ROOT.parent/f).read_bytes())
        if isinstance(a,dict):
            r=[local(a["network"],idx[4],True)]
        else:
            r=[local(t,idx[t["states"]]) for t in a]
        results[f]=r
        for obj in r:
            print(obj["new_states"],obj["saving"][0],obj["price"][1])
    s=json.dumps(results,ensure_ascii=False,indent=1)+"\n"
    path=ROOT/"actual.json"
    if sys.argv[1:]==["--write"]:
        path.write_text(s,encoding="utf8",newline="\n")
    else:
        assert not sys.argv[1:] and path.read_text(encoding="utf8")==s


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
