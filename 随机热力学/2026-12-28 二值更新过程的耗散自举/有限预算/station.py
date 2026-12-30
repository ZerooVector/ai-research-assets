"""Verify a sharp four-state candidate by interval Newton tests."""
from interval import I,J,S,point,variables,a,G,t,H,D,text
from pathlib import Path
import json

def fields(X):
    x,y,z,A,B,m,K,u,v,w,b,c,e=X
    def leaf(f,h):
        p=G(f)/(x-f)
        q=1-t(f)*(h-1)/p
        j=t(f)*(h-1)
        der=-2*(1+a*f)
        F=A*G(f)-m*f-K-t(f)*D(h)-p*D(q)
        err=H(h)-H(q)-B-(f-x)*A
        Fy=A*(der+j)-m+a*D(h)-(der+p)/(x-f)*D(q)
        Fx=p/(x-f)*D(q)-A*j
        grad=(G(f)+(f-x)*j,j,-f)
        return F,err,Fy,Fx,grad
    sy,sz=leaf(y,v),leaf(z,w)
    g,h=sy[-1],sz[-1]
    gx=G(x),t(x)*(u-1),-x
    dx=-2*(1+a*x)*A+a*D(u)-m
    return [G(x)*A-m*x-K-t(x)*D(u),H(u)-B,*sy[:3],*sz[:3],b+c+e-1,
            *(b*gx[i]+c*g[i]+e*h[i] for i in [2,1,0]),b*dx+c*sy[3]+e*sz[3]]

def inverse(M):
    n=len(M)
    mat=[r+[I(int(j==i)) for j in range(n)] for i,r in enumerate(M)]
    for j in range(n):
        k=max(range(j,n),key=lambda i:mat[i][j].absmax())
        mat[j],mat[k]=mat[k],mat[j]
        col=mat[j][j]
        mat[j]=[v/col for v in mat[j]]
        for i in range(n):
            if i!=j:
                mat[i]=[g-mat[i][j]*h for g,h in zip(mat[i],mat[j],strict=True)]
    return [[v.mid() for v in row[n:]] for row in mat]

def dot(a,b):
    return sum(c*d for c,d in zip(a,b,strict=True))

def station():
    X=[I(u) for u in json.loads((Path(__file__).with_name('point.json')).read_bytes())]
    F=fields(X)
    n=len(X)
    assert n==13
    M=[v.g for v in fields(variables(X))]
    T=inverse(M)
    d=10**22
    box=[v.plusminus(d) for v in X]
    Jx=[v.g for v in fields(variables(box))]
    rho=max(sum((I(int(i==j))-dot(r,c)).absmax() for j,c in enumerate(zip(*Jx,strict=True))) for i,r in enumerate(T))
    offset=max(dot(r,F).absmax() for r in T)
    assert rho<S and offset*S+rho*d<d*S
    return box,dict(center_residual=text(max(f.absmax() for f in F)),row_norm=text(rho),
                    shift=text(offset),radius=text(d),root=[list(map(text,(w.l,w.h))) for w in box])

def network(X):
    x,y,z,A,B,m,K,u,v,w,b,c,e=X
    assert y.h<x.l and x.h<z.l and t(z).l>0
    assert min(s.l for s in (u,v,w,b,c,e))>0
    r=[t(o)*g for o,g in [(y,v),(x,u),(z,w)]]
    mu=[c,b,e]
    js=[g*(l-t(s)) for g,l,s in zip(mu,r,[y,x,z],strict=True)]
    L=c*G(y)/(x-y)
    P=e*G(z)/(x-z)
    M=L-js[0]
    N=P-js[2]
    assert min(g.l for g in (L,P,M,N))>0
    chord=(z-x)*(L/M)+(x-y)*(P/N)-(z-y)
    assert chord.l>S
    alpha=[v*g for v,g in zip(mu,r,strict=True)]
    delta=[v*t(s) for v,s in zip(mu,[y,x,z],strict=True)]
    assert all(q.l>0 for q in alpha+delta)
    J=lambda p,q:(p-q)*(p/q).log()
    F=sum(J(p,q) for p,q in zip(alpha,delta,strict=True))+J(L,M)+J(N,P)
    assert F.l<=K.h and F.h>=K.l
    # Times transformed back to the original clock. Reset exit rate is 1+q.
    rate=I(21)/40
    Q=[[I(0),*(2*rate*s for s in alpha)],
       [rate*t(y),I(0),rate*L/c,I(0)],
       [rate*t(x),rate*M/b,I(0),rate*N/b],
       [rate*t(z),I(0),rate*P/e,I(0)]]
    for i,row in enumerate(Q):
        row[i]=-sum(row)
    def pair(i):
        return [text(i.l),text(i.h)]
    det=(y-x)*(t(z)*(w-1)-t(x)*(u-1))-(z-x)*(t(y)*(v-1)-t(x)*(u-1))
    assert det.h<-S
    return dict(mu=list(map(pair,mu)),alpha=list(map(pair,alpha)),delta=list(map(pair,delta)),
                mass_determinant=pair(det),generator=[[pair(g) for g in row] for row in Q],
                chord_gap=pair(chord),flux_ratios=[pair(L/M),pair(N/P)],activity=pair(L+M+N+P),
                per_visit=pair(F),direct=pair(F*7/20),clock=pair(K*7/20))

if __name__=='__main__':
    X,r=station()
    print(r['center_residual'],r['row_norm'],r['shift'])
    print(network(X)['clock'])
