"""Independent evaluation by chord currents with exact reverse pairing."""
from collections import defaultdict
from itertools import combinations,product
from common import Q,lcm


def labels(n):
    E=list(combinations(range(1,n),2));g=len(E);zero=(0,)*g
    shifts=[[zero for j in range(n)] for i in range(n)]
    for l,(i,j) in enumerate(E):
        shifts[i][j]=tuple(int(k==l) for k in range(g))
        shifts[j][i]=tuple(-a for a in shifts[i][j])
    return E,shifts


def chain(A,p,K):
    n=len(A);E,ds=labels(n)
    den=lcm(*(a.denominator for a in p))
    scale=lcm(*(a.denominator for row in A for a in row))
    t=[[int(a*scale) for a in row] for row in A]
    cells={(i,i,(0,)*len(E)):int(a*den) for i,a in enumerate(p)}
    for k in range(K+1):
        assert sum(cells.values())==den
        rev=sum(min(m,cells[j,i,tuple(-b for b in z)]) for (i,j,z),m in cells.items())
        yield Q(rev,den),len(cells)
        if k==K:return
        nxt=defaultdict(int)
        for (i,j,z),m in cells.items():
            for l,a in enumerate(t[j]):
                if a:nxt[i,l,tuple(c+d for c,d in zip(z,ds[j][l]))]+=m*a
        cells=nxt;den*=scale


def literal(A,p,K):
    n=len(A)
    for k in range(K+1):
        S=Q(0)
        for word in product(range(n),repeat=k+1):
            a,b=p[word[0]],p[word[-1]]
            for i,j in zip(word,word[1:]):
                a*=A[i][j]
                b*=A[j][i]
            S+=min(a,b)
        yield S


def scores(p,A,J,K,W):
    """Integer DP. Only off-tree coordinates enter, with terminal potential."""
    n=len(p);E,ds=labels(n)
    assert n==4 and all(sum(row)<=W for row in A)
    assert all(J[i][j]==-J[j][i] for i in range(n) for j in range(n))
    v=J[0]
    c=tuple(J[i][j]+v[i]-v[j] for i,j in E)
    for i,j in product(range(n),repeat=2):
        assert J[i][j]==v[j]-v[i]+sum(u*w for u,w in zip(ds[i][j],c))
    size=2*K+3
    keys=[[j-i+n*sum(a*size**h for h,a in enumerate(ds[i][j])) for j in range(n)] for i in range(n)]
    off=sum((K+1)*size**h for h in range(3))
    count=[[k,0,0,0,W] for k in range(K+1)]
    for i in range(n):
        cells={off*n+i:p[i]}
        for row in count:
            more=defaultdict(int)
            for idx,m in cells.items():
                zz,j=divmod(idx,n)
                z2,l=divmod(zz,size)
                q,r=divmod(z2,size)
                a=v[j]-v[i]+(l-1-K)*c[0]+(r-1-K)*c[1]+(q-1-K)*c[2]
                row[2+int(a>0)-int(a<0)]+=m
                row[4]-=m
                if row[0]<K:
                    for u,w in zip(keys[j],A[j]):
                        more[idx+u]+=m*w
            cells={u:m//W for u,m in more.items() if m>=W}
    assert all(0<=row[-1]<=n+n*row[0]+n*n*row[0]*(2*row[0]+1)**3 for row in count)
    return count
