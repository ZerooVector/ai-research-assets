"""Optional floating-point search, separate from the rational verification."""
from itertools import combinations
from pathlib import Path
import json
import math as m
import numpy as np
from scan import ROOT,FILES


def rows():
    for name in FILES[1:]:
        yield from json.loads((ROOT.parent/name).read_bytes())


def prefix(row,r,n):
    def vals(k):
        f=[float(z[0]) for z in row[k]]
        return f[::-1] if r else f
    mu,x,y=map(vals,['mu','delta','alpha'])
    p,q=map(vals,['N','P'] if r else ['P','N'])
    c=[1.]
    for i,j in zip(p,q):
        c.append(c[-1]*m.sqrt(i*mu[len(c)]/(j*mu[len(c)-1])))
    b=[j/i for i,j in zip(c,mu)]
    t=[i/j for i,j in zip(x,b)]
    u=[i/j for i,j in zip(y,c)]
    g=[-sum(z)/v for v,z in zip(mu,zip(x,p+[0],[0]+q))]
    d=[m.sqrt(z*w/v/o) for z,w,v,o in zip(p,q,mu,mu[1:])]
    c,b,x,y,g=np.array(list(zip(c,b,t,u,g))[:n]).T
    S=np.diag(g)+np.diag(d[:n-1],1)+np.diag(d[:n-1],-1)
    h=np.array([c/c[0],b/b[0],x/c[0],y/b[0]])
    S0=np.zeros((n+1,n+1))
    S0[:n,:n]=S
    return h,S0,c[0]*b[0],d[n-1] if n<len(d)+1 else 0


def build(z,h,S0,E):
    n=h.shape[1]
    O=np.eye(n+1)
    steps=[(n,i) for i in range(n)]+list(combinations(range(n),2))
    for (i,j),v in zip(steps,z[:-2],strict=True):
        c,s=(1-v*v)/(1+v*v),2*v/(1+v*v)
        O[i],O[j]=c*O[i]+s*O[j],-s*O[i]+c*O[j]
    O[1],O[n]=(O[1]+O[n])/m.sqrt(2),(O[1]-O[n])/m.sqrt(2)
    D,w=z[-2:]
    assert w==0
    p=h@O[:,:n].T
    S=O@S0@O.T-D*np.outer(O[:,n],O[:,n])
    edges=S[np.triu_indices(n+1,1)]
    return p,np.r_[edges,O[:,n-1]*E if E else []]


def seed(h,S,e,k,t):
    n=h.shape[1]
    d=S[0,1]
    b=S[1,2]
    P=d*k*t/(e*(1+k))
    rhs=np.array([d*k,-0.,-b*t]+[0.]*(n-3))
    u=np.linalg.solve(S[:n,:n]+P*np.eye(n),rhs)
    K=np.zeros((n,n))
    K[0,1]=-e
    if n>=4:
        dv=abs(u[3])
        K[1,3]=1.3*dv
        K[2,3]=.1*dv
        K[0,3]=.1*dv
        K[0,2]=3*(d*dv+abs(P*u[0]*u[3]))/S[2,3]+dv*10
        K[1,2]=5*dv*(S[0,1]+S[1,2]+abs(S[1,1])+abs(S[3,3]))/S[2,3]
    return np.r_[u/2,K[np.triu_indices(n,1)]/2,P,0.]


def cost(h):
    a,b,x,y=h
    return np.sum((a*y-b*x)*np.log(y/x))


def designs():
    for row in rows():
        cand=[]
        for r in range(2):
            h,S,M,E=prefix(row,r,min(row['B'],4))
            for k in [.05,.1,.25,.5,.7,.9]:
                for t in [.1,.25,.5,.7,.9]:
                    for e in np.geomspace(1.e-8,.01,28):
                        z=seed(h,S,e,k,t)
                        if z[-2]<max(-S.diagonal())*2.:
                            continue
                        p,edges=build(z,h,S,E)
                        if min(edges)<1.e-13 or min(p.flatten())<1.e-4:
                            continue
                        f=M*.35*(cost(h)-cost(p))
                        cand.append((f,r,k,t,e,z,min(edges)))
        a=max(cand,key=lambda a:a[0])
        yield [row['states'],int(a[1]),[format(x,'.16g') for x in a[2:5]],
               [format(x,'.16g') for x in a[5]],format(a[0],'.16g'),len(cand)]


if __name__=="__main__":
    print(json.dumps(list(designs()),indent=1))
