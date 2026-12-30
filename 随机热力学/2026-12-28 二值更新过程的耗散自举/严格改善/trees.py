"""Arborescence coefficients vs. principal minors, using exact arithmetic."""
from collections import Counter
from itertools import permutations,product
import json
import sys
from budget import retain
from rational import Q,transpose,plus,mul,decimals


def det(M):
    total=0
    for p in permutations(range(len(M))):
        t=(-1)**sum(a>b for i,a in enumerate(p) for b in p[i+1:])
        for i,j in enumerate(p):
            t*=M[i][j]
        total+=t
    return total


def coefficients(x,root):
    n=len(x)
    others=[i for i in range(n) if i!=root]
    # Direct enumeration by each non-root's parent.
    c=Counter()
    for row in product(*[[j for j in range(n) if x[i][j] or x[j][i]] for i in others]):
        parent=dict(zip(others,row,strict=True))
        active=set()
        for i in others:
            j=i
            for _ in range(n):
                if j in active or j==root:
                    break
                j=parent[j]
            else:
                break
            active.add(i)
        else:
            poly=[1]
            for i,j in zip(others,row,strict=True):
                new=[0]*(len(poly)+1)
                for k,v in enumerate(poly):
                    new[k]+=v*x[j][i]
                    new[k+1]+=v*x[i][j]
                poly=new
            c.update(dict(enumerate(poly)))
    return [c[i] for i in range(n)]


def minor(x,t,root):
    B=[]
    for i,row in enumerate(x):
        if i==root:
            continue
        z=[-(1+t)*u-(1-t)*x[j][i] for j,u in enumerate(row)]
        z[i]=-sum(z)
        B.append(z[:root]+z[root+1:])
    return det(B)


def flow(n,cycles):
    x=[[0]*n for _ in range(n)]
    for w,p in cycles:
        for i,j in zip(p,p[1:]+p[:1],strict=True):
            x[i][j]+=w
    assert list(map(sum,x))==list(map(sum,transpose(x)))
    return x


def check(x):
    n=len(x)
    d=n-1
    c=coefficients(x,0)
    assert c==c[::-1] and min(c)>0
    for i in range(n):
        assert coefficients(x,i)==c
        for j in range(n+1):
            t=Q(j,n)
            detval=minor(x,t,i)
            expected=sum(c[h]*(1+t)**h*(1-t)**(d-h) for h in range(n))
            assert detval==expected
            assert 2*detval<=sum(c)*((1+t)**d+(1-t)**d)
    return decimals(dict(traffic=x,polynomial=c,equal_minor_checks=n*(n+1)))


def main():
    rows=[]
    for n in range(3,8):
        rows.append(check(flow(n,[(1,list(range(n)))])))
        assert rows[-1]["polynomial"]==[1]*n
    cycles=[(19,[0,1,2,3,4,5]),(3,[5,4,3,2,1,0]),(7,[2,0,4]),(1,[4,0,2]),
            (6,[0,1]),(14,[3,2]),(20,[5,4])]
    x=flow(6,cycles)
    m=[[sum(row) if j==i else -z for j,z in enumerate(row)] for i,row in enumerate(x)]
    assert mul(m,transpose(m))!=mul(transpose(m),m)
    rows.append(check(x))
    for n in range(3,6):
        x=flow(n,[(1,[i,j]) for i in range(n) for j in range(i)])
        rows.append(check(x))
    return rows


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise SystemExit("python -B trees.py [--write]")
    out=main()
    retain("trees.json",json.dumps(out,indent=1)+"\n",bool(sys.argv[1:]))
    print(len(out),sum(t["equal_minor_checks"] for t in out))
