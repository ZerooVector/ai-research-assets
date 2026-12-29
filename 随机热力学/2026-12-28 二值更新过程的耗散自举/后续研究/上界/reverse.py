"""Reverse recursion with exact ratios and a separate decimal check, no solver."""
import csv
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from hashlib import sha256

from chain import HERE, a, mesh


def dec(x):
    return D(x.numerator)/D(x.denominator)


def check(row):
    n=int(row["subdivisions"])
    x,m,p=mesh(n)
    d=[v*(1-a*z) for z,v in zip(x,m)]
    # Start at the last atom, independently reconstruct right-to-left.
    P,N=[],[]
    slope=current=Q(0)
    for i in range(len(x)-1,0,-1):
        step=x[i]-x[i-1]
        backward=(slope + m[i]*(a+3*x[i]) - d[i]*x[i])/step
        current+=d[i]-p[i]
        forward=backward+current
        assert min(forward, backward)>0
        P.append(forward)
        N.append(backward)
        slope=step*forward
    assert current==p[0]-d[0] and slope==d[0]*x[0]-m[0]*(a+3*x[0])
    P.reverse()
    N.reverse()
    digest=sha256()
    for vec in (x,m,p,d,P,N):
        for y in vec:
            digest.update(("%d/%d\n"%(y.numerator,y.denominator)).encode("ascii"))
    assert digest.hexdigest()==row["sha256"]
    with localcontext() as ctx:
        ctx.prec=42
        j=sum(dec(b-c)*dec(b/c).ln() for b,c in zip(P+p,N+d))
        rate=j*7/20
        assert D(row["lower"])<rate<D(row["upper"])
        # Exit rate from a B vertex, original time.
        exits=[(b+c+e)*Q(21,40)/u for b,c,e,u in zip(P+[0],[0]+N,d,m)]
        peak=max(max(exits),Q(21,20))
        print(n,"cost",f"{rate:.20f}","max exit",f"{dec(peak):.8g}")


if __name__=="__main__":
    with (HERE/"bounds.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            check(row)
    x,_,_=mesh(64, Q(1), Q(1,2))
    idx=next(i for i,(v,w) in enumerate(zip(x,x[1:])) if w<=v)
    print("Rejected plain interpolation at n=64, zero-based index",idx,
          "gap",str(x[idx+1]-x[idx]))
