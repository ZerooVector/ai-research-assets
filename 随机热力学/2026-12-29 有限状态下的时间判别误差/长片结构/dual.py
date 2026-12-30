"""Continuous, finite-support-aware lower certificates at v=1."""
from bounds import ROOT, S, I, Q, box, PI, T, C2, exp, log, trig, price, E, check, up
from functools import lru_cache
import json

GRID=65536
CUTS=(0,1782,5315,10420,GRID//2)


@lru_cache(None)
def grid_prices(n):
    w=E
    z=exp(Q(-1,n))
    costs=[]
    for i in range(n//2+1):
        y=price((box(Q(n-i,n)),w))
        if i:
            assert y.l>0
        else:
            assert y.l<=0<=y.h
        costs.append(y.l)
        w=w*z
    return costs


def normalized(weights,scale):
    assert type(scale)==int and all(type(x)==int and x>=0 for x in weights)
    full=[scale-sum(weights)]+weights
    assert full[0]>0
    return [box(Q(x,scale)) for x in full]


def kl_value(p):
    a=box(0)
    for j,d in enumerate(p):
        if d.h:
            q=2*PI*j
            P=2*T*(2 if j else 1)/(1+q*q)
            a+=d*log(P/d)
    return exp(a)


def intervals(idx,cuts):
    if idx==0:
        return [(0,cuts[-1])]
    l,r=cuts[idx-1:idx+1]
    return [(a,b) for a,b in [(0,l),(r,cuts[-1])] if a<b]


@lru_cache(None)
def differences(n):
    return [S-t.l for t in trig(n)]


def certify(p_vec,scale,mask,n=GRID):
    p=normalized(p_vec,scale)
    B=kl_value(p)
    cost=grid_prices(n)
    diff=differences(n)
    # The fourth derivative bound for c is <20, including both endpoints.
    q2=[(2*PI*j)**2 for j in range(1,len(p))]
    M4=sum(a*t*t for a,t in zip(p[1:],q2))+20
    interpolation=M4/(96*n*n)
    at0=(C2-sum(a*t for a,t in zip(p[1:],q2)))/2
    m=None
    nodes=0
    for l,r in mask:
        assert 0<=l<r<=n//2
        for i in range(l,r+1):
            if i==0:
                val=at0.l
            else:
                f=cost[i]*scale-sum(z*diff[i*j%n] for j,z in enumerate(p_vec,1))
                val=(f*n*n)//(scale*i*i)
            if m is None or val<m[0]:
                m=val,i
            nodes+=1
    residual=m[0]-interpolation.h
    assert residual>0,(m,interpolation.show())
    return {"checked":mask,"nodes":nodes,"minimum_index":m[1],
            "at_node_lower":I(m[0],m[0]).show()[0],
            "interpolation_bound":interpolation.show()[1],
            "margin_lower":I(residual,residual).show()[0],"dual_value":B.show(20)}


if __name__=="__main__":
    data=json.loads((ROOT/"witness.json").read_bytes())
    assert CUTS[0]==0 and CUTS[-1]==GRID//2 and list(CUTS)==sorted(set(CUTS))
    assert len(data["weights"])==len(CUTS)==5
    results=[]
    for i,p in enumerate(data["weights"]):
        assert len(p)==256
        rec=certify(p,data["scale"],intervals(i,CUTS))
        assert Q(rec["dual_value"][0])>Q("0.94290812" if i else "0.942907738")
        print(i,rec["dual_value"],rec["margin_lower"],flush=True)
        results.append(rec)
    check("dual.json",{"grid":GRID,"partition":CUTS,"results":results})
