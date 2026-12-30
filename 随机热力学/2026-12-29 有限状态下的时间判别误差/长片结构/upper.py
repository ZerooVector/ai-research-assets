"""Fold ALL integer peaks by residue classes; upper witnesses at v=1."""
from bounds import ROOT, S, Q, I, box, exp, trig, c, T, check
import json


def evaluate(n,ix,wt):
    assert type(n)==int and n>=64 and n%2==0
    assert len(set(ix))==len(ix)==len(wt)>0 and all(type(i)==int and 0<i<=n//2 for i in ix)
    assert all(type(x)==str and Q(x)>0 for x in wt)
    t=trig(n)
    e=exp(Q(1,n))
    a=(e-1/e)*T/(2*n)
    b=(e+1/e)/2
    w=list(map(box,wt))
    z=sum(r*c(Q(i,n)) for r,i in zip(w,ix))
    norm=box(0)
    B=box(0)
    for j in range(n//2+1):
        p=a*(1 if j==0 or 2*j==n else 2)/(b-t[j])
        h=z+sum(r*(t[i*j%n]-1) for r,i in zip(w,ix))
        norm+=p
        B+=p*exp(h)
    assert norm.l<=S<=norm.h and (norm.h-norm.l)*10**23<S
    assert S*9//10<B.l<=B.h<S and (B.h-B.l)*10**23<S
    return {"n":n,"atoms":len(ix),"price":z.show(),"mass":norm.show(23),"value":B.show(20)}


if __name__=="__main__":
    data=json.loads((ROOT/"witness.json").read_bytes())
    results=[]
    for trial,k,ceiling in zip(data["trials"],[1,2,3,5,133],
            ["0.94372734","0.94293317","0.94291034","0.942908039","0.942907892"],strict=True):
        record=evaluate(*trial)
        assert record["atoms"]==k and Q(record["value"][1])<Q(ceiling)
        print(k,record["value"],flush=True)
        results.append(record)
    check("upper.json",results)
