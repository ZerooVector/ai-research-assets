"""Second audit of rapid-flip witnesses without the generating code."""
import json
import sys
from fractions import Fraction as Q
from decimal import Decimal, localcontext
from pathlib import Path
from moment_audit import solve, inside


def log_box(t):
    # Decimal.ln is correctly rounded (half-even). Widen both the input and output.
    with localcontext() as ctx:
        ctx.prec=62
        c=Decimal(t.numerator)/Decimal(t.denominator)
        return Q(c.next_minus().ln().next_minus()),Q(c.next_plus().ln().next_plus())


def check(row):
    d,g=Q(row["d"]),Q(row["g"])
    n=6
    z=1-d*d
    c=2+2*g-z
    pi=list(map(Q,row["pi"]))
    A=[list(map(Q,r)) for r in row["Q"]]
    L=range(n)
    assert len(pi)==len(A)==n and sum(pi)==1 and min(pi)>0
    assert all(sum(r)==0 and len(r)==n for r in A)
    for j in L:
        assert sum(pi[i]*A[i][j] for i in L)==0
    M=[[A[i][j] if (i>=3)!=(j>=3) else 0 for j in L] for i in L]
    for i in L:
        for j in L:
            assert sum(M[i][k]*M[k][j] for k in L)==(i==j)*z
    t=list(map(sum,M))
    B=[[M[i][j]-A[i][j] for j in L] for i in L]
    u=solve(B)
    for k in (range(3),range(3,6)):
        assert sum(pi[i] for i in k)==sum(pi[i]*t[i] for i in k)==Q(1,2)
        assert 2*sum(pi[i]*u[i] for i in k)==(1+2*g)/c
    # Differentiate G''(x)=pi M exp(Tx) M 1 once, with T=-B.
    diff=-sum(pi[i]*M[i][j]*B[j][k]*t[k] for i in L for j in L for k in L)-(c-2*(1+g)*z)
    r=row["grid"][row["best"]-1]
    assert diff<0
    inside(diff,r["third_difference"])
    inside(max(-A[i][i] for i in L),r["max_exit"])
    low,high=[d*x for x in log_box((1+d)*(g+d)/((1-d)*(g-d)))]
    for i in L:
        for j in L:
            if i==j:
                continue
            a,b=pi[i]*A[i][j],pi[j]*A[j][i]
            assert a>=0 and (a==0)==(b==0)
            if a:
                l,h=log_box(a/b)
                low-=a*h
                high-=a*l
    assert low>0 and high>=low
    for x in low,high:
        inside(x,r["saving"])


if __name__=="__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise RuntimeError("Use without -O or arguments.")
    data=json.loads(Path(__file__).with_name("rapid_examples.json").read_bytes())
    for r in data:
        check(r)
    print(len(data),"archived chains passed exact matrix and Decimal checks.")
