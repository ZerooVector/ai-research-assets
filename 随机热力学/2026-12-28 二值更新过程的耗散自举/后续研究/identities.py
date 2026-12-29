"""Test the mixed resolvent identity on small nonsymmetric exact examples."""
import sys
from pathlib import Path
from fractions import Fraction as Q

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"复现"))
from upper import read, a

if not __debug__:
    raise RuntimeError("Do not disable assertions.")


def generate(n):
    x,mu,alpha = read("public_witness.json",n)
    S = [[Q(0)]*n for _ in x]
    j = b = Q(0)
    for i in range(n):
        S[i][i] = a*x[i]-1
        j += alpha[i]-mu[i]*(1-a*x[i])
        if i+1<n:
            u = x[i+1]-x[i]
            b += mu[i]*(-2*x[i]-a*(1+x[i]**2))
            S[i][i+1] = b/u/mu[i]
            b -= j*u
            S[i+1][i] = b/u/mu[i+1]
    for i in range(n):
        S[i][i] -= sum(S[i])-S[i][i]
        assert all(v>0 for v in S[i][max(0,i-1):i]+S[i][i+1:i+2])
        assert sum(t*y for t,y in zip(S[i],x))==-a-3*x[i]
    T = [[S[j][i]*mu[j]/mu[i] for j in range(n)] for i in range(n)]
    assert all(sum(row)*m==-v for row,m,v in zip(T,mu,alpha))
    return S,T,mu


def coord(S,s):
    n = len(S)
    d = (s+3)/a
    C = (s+1)*d+a
    M = [[s*(i==j)-t for j,t in enumerate(row)]+[C] for i,row in enumerate(S)]
    for i in range(n):
        pivot = M[i][i]
        M[i] = [t/pivot for t in M[i]]
        for j in range(n):
            if j!=i:
                M[j] = [u-M[j][i]*v for u,v in zip(M[j],M[i])]
    return [row[-1]-d for row in M]


if __name__=="__main__":
    count = 0
    for n in (3,4,5,6):
        S,T,m = generate(n)
        discounts = [Q(1,2),Q(5),Q(16),Q(17),Q(30)]
        X,Y = [[coord(gen,s) for s in discounts] for gen in (S,T)]
        assert X[0]==X[-1] and Y[0]!=Y[-1]
        for x in X:
            for y in Y:
                assert sum(p*u*v for p,u,v in zip(m,x,y))==-1
                assert sum(p*u for p,u in zip(m,x))==sum(p*v for p,v in zip(m,y))==0
                assert -sum(p*sum(row)*v for p,row,v in zip(m,S,y))==a
                assert -sum(p*sum(row)*u for p,row,u in zip(m,T,x))==a
                count += 1
    print("Exact forward/backward moment tests:",count)
