"""Build new exact feasible chains by splitting visits and optimizing their log-cost.
The 90-phase seed is public input from ZerooVector, see 来源与复现.md.
"""
import json
from pathlib import Path
from fractions import Fraction as F
import csv
from verify import neglog, floor

ROOT=Path(__file__).resolve().parent
a=F(19,21)
def ends(z,interior,t):
    right=(t-z[0]-sum((x-z[0])*y for x,y in zip(z[1:-1],interior)))/(z[-1]-z[0])
    return [1-right-sum(interior),*interior,right]

def exact(z,mu,alpha):
    n=len(z)
    assert len(alpha)==len(mu)==n
    assert all(u<v for u,v in zip(z,z[1:]))
    assert sum(mu)==sum(alpha)==1 and min(mu+alpha)>0
    assert sum(t*p for t,p in zip(z,mu))==0 and sum(t*p for t,p in zip(z,alpha))==a
    delta=[v*(1-a*x) for v,x in zip(mu,z)]
    assert sum(delta)==1 and min(delta)>0
    flux=F(0)
    conductance=F(0)
    left,right=[],[]
    for i,(x,y) in enumerate(zip(z,z[1:])):
        flux+=alpha[i]-delta[i]
        conductance+=mu[i]*(-2*x-a*(1+x*x))
        l=conductance/(y-x)
        conductance-=flux*(y-x)
        r=conductance/(y-x)
        assert min(l,r)>0
        left.append(l)
        right.append(r)
    for i,x in enumerate(z):
        balance=alpha[i]-delta[i]
        gen=-x*delta[i]
        if i>0:
            balance+=left[i-1]-right[i-1]
            gen+=right[i-1]*(z[i-1]-x)
        if i<n-1:
            balance+=right[i]-left[i]
            gen+=left[i]*(z[i+1]-x)
        assert balance==0 and gen==mu[i]*(-a-3*x)
    lo=hi=F(0)
    for p,q in zip(alpha+left,delta+right):
        if p<q:p,q=q,p
        u=q/p
        # neglog rounds down each reduced log term to 14 places.
        l=neglog(u)
        bits=max(0,u.denominator.bit_length()-u.numerator.bit_length()+1)
        err=F(2*(bits+1),10**14)
        lo+=floor((p-q)*l)
        hi-=floor(-(p-q)*(l+err))
    return lo*7/20,hi*7/20

def read(source, n):
    data=json.loads((ROOT/source).read_text(encoding="utf-8"))
    assert data["q"]=="1/20"
    v=[F(i,data["scale"]) for i in data["witnesses"][str(n)]]
    assert len(v)==3*n-4
    z=v[:n]
    return z,ends(z,v[n:2*n-2],0),ends(z,v[2*n-2:],a)

def certify():
    rows=[]
    for source in ("public_witness.json","new_witness.json"):
        if not (ROOT/source).exists():continue
        for m in json.loads((ROOT/source).read_text())["witnesses"]:
            l,h=exact(*read(source,int(m)))
            row=dict(input=source,states=int(m)+1,low_floor_12=l*10**12//1,
                     high_ceil_12=-((-h)*10**12//1))
            rows.append(row)
            print(row)
    with (ROOT/"witness_bounds.csv").open("w",encoding="utf8",newline="") as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        table.writeheader()
        table.writerows(rows)

if __name__=="__main__":
    certify()
