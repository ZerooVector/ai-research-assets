"""Optional search behind large.py, NumPy 2.5.5 and SciPy 1.18.1.
Single-thread BLAS. Floating point outputs may depend on platform.
Always certify the listed rational input instead of the optimizer result.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
K,L=512/729,256/81

def points(t):
    n=len(t)//2
    gaps=softmax(np.r_[t[:n],0])*2
    x=-1+np.cumsum(gaps[:-1])
    d=np.exp(t[n:])
    return x,d,gaps

def pack(x,d):
    dd=np.diff(np.r_[-1,x,1])
    return np.r_[np.log(dd[:-1]/dd[-1]),np.log(d)]

def data(t):
    x,d,gaps=points(t)
    n=len(x)
    z=np.sqrt(d)
    lm=z*(1+x)
    rm=z*(1-x)
    A=np.outer(lm,rm)/3
    M=np.triu(A)+np.triu(A,1).T
    mu,R=np.linalg.eigh(M)
    V=z*(1-x*x)
    Y=V*x
    p=R.T@V; q=R.T@Y
    return x,d,gaps,z,M,mu,R,V,Y,p,q,lm,rm

def obj(t,code=None,tau=0):
    x,d,gaps,z,M,mu,R,V,Y,p,q,lm,rm=data(t)
    s=np.sign(p*q) if code is None else code
    U=64/243*tau
    f=K*((s*p)@q)-L*(V@M@V)-U*(V@V)
    gY=K*(R@(s*p))
    gV=K*(R@(s*q))-2*L*(M@V)-2*U*V
    gV+=gY*x
    dm=mu[:,None]-mu[None,:]
    mat=np.outer(q,p)
    A=(mat+mat.T)*.5*(s[:,None]-s[None,:])/np.where(np.abs(dm)>1e-15,dm,1.)
    gm=K*(R@A@R.T)-L*np.outer(V,V)
    gx=V*gY-2*x*z*gV+2/3*z*(np.triu(gm,1)@rm-np.tril(gm,-1)@lm-x*z*np.diag(gm))
    gd=.5*gV*V+np.sum(gm*M,axis=1)
    gg=np.r_[np.cumsum(gx[::-1])[::-1],0]
    gg=gaps*(gg-np.dot(gaps,gg)*.5)
    return -f, -np.r_[gg[:-1],gd]

def solve(x,d,code=None,tau=0,iter=600):
    t=pack(x,d)
    bounds=[(-9.5,9.5)]*len(x)+[(-11,7)]*len(d)
    return minimize(obj,t,args=(code,tau),jac=True,method="L-BFGS-B",bounds=bounds,
                    options=dict(maxiter=iter,ftol=3.e-16,gtol=1e-12,maxcor=35,maxls=40))

def report(t):
    x,d,gaps,z,M,mu,R,V,Y,p,q,lm,rm=data(t)
    print('value',-obj(t)[0], 'norm',np.linalg.norm(obj(t)[1]))
    print('x',x,'d',d)
    print('ev',1/mu[::-1], 'products',(p*q)[::-1], 'ratio',(q/p)[::-1],flush=True)
def increment(t, count=4, tau=0):
    x,d,gaps=points(t); n=len(x)
    grid=np.r_[-1,x,1]
    seeds=[]
    for i in range(len(gaps)):
        for v in (.25,.5,.75):
            if gaps[i]<.0002:continue
            for w in (.002,.04,.2):
                a=np.insert(x,i,grid[i]+v*gaps[i]); b=np.insert(d,i,w)
                s=pack(a,b)
                seeds.append((-obj(s,None,tau)[0],a,b))
    seeds.sort(reverse=True,key=lambda z:z[0])
    cand=[]
    for v,a,b in seeds[:count]:
        r=solve(a,b,None,tau)
        cand.append((r.fun,r.x))
    return min(cand,key=lambda z:z[0])[1]
X0=[-.933,-.663,.6,.855]
D0=[2.3,.2,.133,.5]

if __name__ == '__main__':
    np.set_printoptions(precision=10,linewidth=310)
    t=solve(X0,D0).x
    for n in range(5,31):
        t=increment(t,8)
        print(n,-obj(t)[0],np.linalg.norm(obj(t)[1]),flush=True)
        if n in (10,14,18,24,30):
            report(t)
