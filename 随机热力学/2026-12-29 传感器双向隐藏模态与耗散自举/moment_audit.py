"""Read saved generators, compute statistics in the original state basis."""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys
from verify import log_bounds


def solve(A):
    # Gaussian elimination for A x = 1 without matrix inversion.
    n = len(A)
    b = [r+[Q(1)] for r in A]
    for i in range(n):
        assert b[i][i] > 0
        for j in range(i+1,n):
            c = b[j][i]/b[i][i]
            b[j] = [a-c*v for a,v in zip(b[j], b[i])]
    x = [0]*n
    for i in range(n-1,-1,-1):
        x[i] = (b[i][n]-sum(u*v for u,v in zip(b[i][:n],x)))/b[i][i]
    assert all(sum(a*b for a,b in zip(r,x))==1 for r in A)
    return x


def inside(v, interval):
    assert Q(interval[0]) <= v <= Q(interval[1])


def check(row):
    d, g = Q(row["d"]), Q(row["g"])
    s2, R = 1-d*d, (1+2*g)/(1+2*g+d*d)
    n = row["states"]
    pi = list(map(Q,row["pi"]))
    A = [list(map(Q,r)) for r in row["Q"]]
    L = range(n)
    assert n in (6,8) and len(A)==len(pi)==n and sum(pi)==1 and min(pi)>0
    assert all(len(r)==n and sum(r)==0 for r in A)
    M = [[A[i][j] if (2*i<n)!=(2*j<n) else 0 for j in L] for i in L]
    X = solve([[M[i][j]-A[i][j] for j in L] for i in L])
    for j in L:
        assert sum(pi[i]*A[i][j] for i in L)==0
    z = [Q(1)]*n
    moments = []
    for _ in range(4):
        z = [sum(m*x for m,x in zip(r,z)) for r in M]
        moments.append(z)
    best = row["grid"][row["best_tau0_exponent"]-1]
    for half in (range(n//2),range(n//2,n)):
        mass = sum(pi[i] for i in half)
        assert mass == Q(1,2) and sum(pi[i]*X[i] for i in half)==mass*R
        mean = [sum(pi[i]*v[i] for i in half)/mass for v in moments]
        assert mean[:2]==[1,s2] and mean[3] > s2*s2
        inside(mean[3]-s2*s2,best["four_flips_excess"])
    # Sum directed KL over every edge, independent of the paired assembly.
    lo,hi = [d*v for v in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    for i in L:
        for j in L:
            if i==j:
                continue
            a,b=pi[i]*A[i][j],pi[j]*A[j][i]
            assert a>=0 and (a>0)==(b>0)
            if a:
                left,right=log_bounds(a/b)
                lo-=a*right
                hi-=a*left
    # The stored intervals use the paired cost. Require positive independent bounds and overlap.
    assert lo>0 and max(lo,Q(best["saving"][0])) <= min(hi,Q(best["saving"][1]))
    inside(max(-A[i][i] for i in L),best["max_exit"])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv)!=1:
        raise RuntimeError("Use without -O or arguments.")
    rows=json.loads(Path(__file__).with_name("two_moments.json").read_bytes())
    for r in rows:
        check(r)
    print(len(rows),"saved generators independently checked.")
