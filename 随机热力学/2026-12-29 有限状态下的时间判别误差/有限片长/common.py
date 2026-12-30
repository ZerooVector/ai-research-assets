"""Small rational / fixed-point helpers. All proof calculations use the standard library."""
from fractions import Fraction as Q
from pathlib import Path
from functools import lru_cache
from math import factorial, lcm
import sys,json

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from arith import shown,exp_range,S,ceil
if not __debug__:
    raise RuntimeError("Please enable assertions")


def emit(name,data):
    t=json.dumps(data,ensure_ascii=False,indent=2,default=str,allow_nan=False)+"\n"
    if sys.argv[1:]==["--write"]:
        (ROOT/name).write_text(t,encoding="utf8",newline="\n")
    else:
        assert not sys.argv[1:]
        assert (ROOT/name).read_text(encoding="utf8")==t,name
    print(name,len(t.encode("utf8")),"bytes checked",flush=True)


def check_flow(F,p,total=1):
    n=len(p)
    assert sum(p)==1 and min(p)>=0
    assert all(F[i][i]==0 for i in range(n)) and len(F)==n
    assert all(len(row)==n and min(row)>=0 for row in F)
    assert all(bool(F[i][j])==bool(F[j][i]) for i in range(n) for j in range(n))
    assert sum(map(sum,F))==total
    assert list(map(sum,F))==list(map(sum,zip(*F)))


@lru_cache(1024)
def exp_bounds(t):
    a,b=exp_range(t)
    return Q(a,S),Q(b,S)


def poisson(lam,K):
    assert 0<lam<=20
    a,b=exp_bounds(-lam)
    coeff=[lam**k/factorial(k) for k in range(K+1)]
    assert sum(coeff)*a<=1 and K+2>lam
    tail=coeff[-1]*lam/(K+1)/(1-lam/(K+2))
    assert (sum(coeff)+tail)*b>=1
    return [a*c for c in coeff],b*tail


def transition(F,p,x,rate):
    n=len(p)
    assert min(p)>0
    m=[[x*z/(rate*pi) for z in row] for pi,row in zip(p,F)]
    for i in range(n):
        m[i][i]=1-sum(m[i])
        assert 0<=m[i][i]<=1
    assert [sum(p[i]*m[i][j] for i in range(n)) for j in range(n)]==p
    return m


def mass_grid(n,L):
    from itertools import combinations
    for a in combinations(range(1,L),n-1):
        yield [Q(j-i,L) for i,j in zip((0,)+a,a+(L,))]


def b2(x):
    return shown(x[0],x[1],18)


def box(x):
    return {"B":b2(x),"error_percent":shown(50*x[0],50*x[1],16)}
