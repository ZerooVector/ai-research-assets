"""Small dense rational linear algebra used by the independent checks."""
from fractions import Fraction as Q

if not __debug__:
    raise RuntimeError("Run with all assertions enabled.")


def zeros(n,m):
    return [[Q(0)]*m for _ in range(n)]


def eye(n):
    return [[Q(i==j) for j in range(n)] for i in range(n)]


def transpose(a):
    return [list(r) for r in zip(*a,strict=True)]


def dot(x,y):
    return sum((u*v for u,v in zip(x,y,strict=True)),Q(0))


def act(a,x):
    return [dot(u,x) for u in a]


def mul(a,b):
    return [act(transpose(b),u) for u in a]


def inv(a):
    n=len(a)
    r=[list(map(Q,x))+e for x,e in zip(a,eye(n),strict=True)]
    for i in range(n):
        j=next(j for j in range(i,n) if r[j][i])
        r[i],r[j]=r[j],r[i]
        q=r[i][i]
        r[i]=[x/q for x in r[i]]
        for j in range(n):
            if i!=j:
                r[j]=[x-r[j][i]*y for x,y in zip(r[j],r[i],strict=True)]
    assert [row[:n] for row in r]==eye(n)
    return [row[n:] for row in r]


def plus(*mats):
    return [[sum(c,Q(0)) for c in zip(*rows,strict=True)] for rows in zip(*mats,strict=True)]


def scale(t,a):
    return [[t*x for x in r] for r in a]


def outer(x,y):
    return [[u*v for v in y] for u in x]


def block(a,b):
    n=len(a)
    m=len(b)
    return [r+[Q(0)]*m for r in a]+[[Q(0)]*n+r for r in b]


def vec(*args):
    return [sum(x,Q(0)) for x in zip(*args,strict=True)]


def times(t,x):
    return [t*u for u in x]


def projector(x):
    return scale(1/dot(x,x),outer(x,x))


def dual(x):
    return times(1/dot(x,x),x)


def decimals(a):
    if isinstance(a,(list,tuple)):
        return [decimals(v) for v in a]
    if isinstance(a,dict):
        return {k:decimals(v) for k,v in a.items()}
    if isinstance(a,Q):
        return str(a)
    return a
