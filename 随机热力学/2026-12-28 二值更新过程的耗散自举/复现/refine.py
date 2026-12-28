"""Rational barycentric refinement. No solver or randomness."""
import json
from fractions import Fraction as F
from upper import ROOT, a, read, ends, exact

def refine(z,mu,al,factor):
    n=len(z)
    v=list(z)
    m=list(mu)
    p=list(al)
    for i in range(2,n-2):
        v.append((z[i]+z[i+1])/2)
        for u,w in ((mu,m),(al,p)):
            value=factor*(u[i]+u[i+1])/2
            w[i]-=value/2
            w[i+1]-=value/2
            w.append(value)
    return list(map(list,zip(*sorted(zip(v,m,p)))))

if __name__=="__main__":
    seed=read("public_witness.json",90)
    scale=10**24
    results={}
    for j in range(3):
        new=refine(*seed,F(1,2))
        n=len(new[0])
        v=[round(t*scale) for t in new[0]+new[1][1:-1]+new[2][1:-1]]
        z=[F(t,scale) for t in v[:n]]
        mu=ends(z,[F(t,scale) for t in v[n:2*n-2]],0)
        al=ends(z,[F(t,scale) for t in v[2*n-2:]],a)
        seed=z,mu,al
        l,h=exact(*seed)
        print(n,float(h))
        results[str(n)]=v
    (ROOT/"new_witness.json").write_text(json.dumps(dict(q="1/20",scale=scale,witnesses=results),indent=2)+"\n",encoding="utf8",newline="\n")
