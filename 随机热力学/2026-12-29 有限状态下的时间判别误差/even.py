"""Constructive lower bounds for even budgets. Pure integer and rational checks."""
from math import isqrt
from arith import F,shown,emit


def coloring(n):
    """Return (u,v,group,index), vertices numbered 0,...,2n+1."""
    m = n+1
    k = n//2
    t = n-k
    labels = range(m)
    edges = []
    # Groups of regular arrows of mass proportional to 1, by direction.
    for s in (0,m):
        for r in range(1,k+1):
            for i in labels:
                edges.append((s+i,s+(i+r)%m,0,r-1))
    if n%2:
        for i in range(t):
            edges.extend(((i,i+t,0,k),(i+t,m+i+t,0,k),
                          (m+i+t,m+i,0,k),(m+i,i,0,k)))
    for r in range(n%2,m):
        a = r-n%2
        for i in labels:
            u,v = i,m+(i+r)%m
            if a<=k:
                edges.append((u,v,1,a))
            else:
                edges.append((v,u,2,a-k-1))
    return edges


def verify(n):
    edges = coloring(n)
    m,k,t = n+1,n//2,n-n//2
    N = 2*m
    assert len(edges)==N*(N-1)//2
    assert len({tuple(sorted((i,j))) for i,j,a,b in edges})==len(edges)
    neighbors = [[[] for i in range(N)] for z in (0,1)]
    for i,j,a,b in edges:
        assert 0<=i<N and 0<=j<N and i!=j
        neighbors[0][i].append((a,b))
        neighbors[1][j].append((a,b))
    sizes = {0:t,1:k+1,2:k}
    for s,tab in enumerate(neighbors):
        for i,L in enumerate(tab):
            c = 1 if (i<m)==(s==0) else 2
            assert sorted(L)==[(0,j) for j in range(t)]+[(c,j) for j in range(sizes[c])]
    # Prove the exact irrational bounds by bracketing rho, and test a rational realization.
    B = 10**28
    r2 = F(2*k*k*(k+1)**2,k*k+(k+1)**2)
    r = F(isqrt((B*B*r2)//1),B)
    assert k<=r and r*r<=r2<(r+F(1,B))**2
    x,y = t+r,t+r+F(1,B)
    a,b = 1-1/x**2,1-1/y**2
    upper = 1-(F(1,n*n)+F(1,(n+1)**2))/2
    assert 1-F(1,n**2)<a<=b<upper<1-F(1,(n+1)**2)
    assert F(0)<upper-b and upper-a<4*F(1,n**4)
    masses = [1/x,r/((k+1)*x),r/(k*x)]
    left = [F(0),t/x,t/x]
    s = sum(masses[c]*((left[c]+(j+F(1,2))*masses[c]-F(1,2))**2)
            for i,u,c,j in edges)
    value = 12*s/N
    assert value==1-(t+r**3/r2)/x**3 and 0<=b-value<F(1,10**26)
    return dict(N=N,k=k,t=t,edge_count=len(edges),achievable=shown(a,b,17),
                degree_ceiling=shown(upper,upper,17),gap_times_n4=shown((upper-b)*n**4,(upper-a)*n**4,12))


if __name__=="__main__":
    emit("even.json",[verify(n) for n in list(range(2,41))+[50,51,100,101]])
