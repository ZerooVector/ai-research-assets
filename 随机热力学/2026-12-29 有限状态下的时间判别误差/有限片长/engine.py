"""Search only. Integer scores are updated in the outer loop; floating point gradients."""
import numpy as np
from scipy.optimize import minimize,brentq
from scipy.special import gammaln
import time,sys,json
from pathlib import Path

# Initial parameter lists as published in the companion study, see 检验.md.

BASE={4:([.276282,.247675],[1.041039,.766157,1.093185,.710885,1.053759,1.],[1.001173,1.022414,1.037027,1]),
      5:([.607958,1],[.740110,1],[1]*5),
      7:([.569303,.777440,1],[.670921,.862480,1],[1]*7)}
m=2*np.tanh(1)
x=4.

def graph(n):
    if n==4:
        edges=[(0,1),(0,2),(1,2),(1,3),(2,3),(3,0)]
        p,r=BASE[n][0];j=np.array([1-p,p,1-p-r,r,1-r,1.])
        t=np.array(BASE[n][1])
    else:
        edges=[(i,(i+l+1)%n) for i in range(n) for l in range(n//2)]
        j=np.tile(BASE[n][0],n);t=np.tile(BASE[n][1],n)
    return np.array(edges),j,t,np.array(BASE[n][2],float)


def matrix(n,e):
    # Signed chord currents determine all remaining tree currents.
    ii,jj=e.T
    forest=np.nonzero((ii==0)|(jj==0))[0]
    co=np.nonzero((ii!=0)&(jj!=0))[0]
    A=(np.eye(n)[ii]-np.eye(n)[jj]).T
    J=np.eye(len(e))[:,co]
    J[forest,:]=-np.linalg.solve(A[1:,forest],A[1:,co])
    assert np.max(np.abs(A@J))==0
    return co,J


def flow(n,e,j,t):
    t=np.asarray(t)
    a=brentq(lambda a: j@(a*t-(m/2)/np.tanh(a*t)),0.02/max(t),4/min(t),xtol=1e-14)
    t=a*t
    y=j/np.tanh(t); scale=y.sum()
    F=np.zeros((n,n)); ii,jj=e.T
    F[ii,jj]=(y+j)/(2*scale);F[jj,ii]=(y-j)/(2*scale)
    return F,t


def setup(n):
    e,j,t,h=graph(n)
    co,L=matrix(n,e)
    return e,co,L,np.r_[j[co]/j[co][-1],np.log(t),np.log(h)]


def network(y,env):
    n,e,co,L=env
    R=len(e);g=len(co)
    w=y[:g]
    j=L@w
    ts=np.exp(y[g:g+R]);h=np.exp(y[-n:])
    F,t=flow(n,e,j,ts)
    p=F.sum(1)*h;p/=p.sum()
    return F,p,t,j,h


def mapping(y,env,deriv=False):
    n,e,co,L=env
    R=len(e);g=len(co);ii,jj=e.T
    w=y[:g];j=L@w
    ts=np.exp(y[g:g+R]);h=np.exp(y[-n:])
    F,t=flow(n,e,j,ts)
    f=F.sum(1);p=f*h;Z=p.sum();p/=Z
    if not deriv: return F,p,t
    def chain(dF,dp):
        # derivative of normalization of p and primary flow
        dp=(dp-dp@p)/Z
        dh=dp*f*h
        dF=dF+(dp*h)[:,None]
        coth=1/np.tanh(t)
        z=coth**2-1
        dF=(dF-np.sum(F*dF))/(j@coth)
        plus,minus=dF[ii,jj],dF[jj,ii]
        dw0=(plus+minus)*.5
        dj=(plus-minus)*.5+dw0*coth
        dt=-dw0*z*j
        # remove common scale via FOC for entropy
        a=1+m*.5*z; b=t-m*.5*coth
        lam=(dt@t)/((j*a)@t)
        dj-=lam*b
        dt-=lam*j*a
        return np.r_[L.T@dj,dt*t,dh]
    return F,p,t,chain


def marks(env,t,grid):
    n,e,_,_=env
    R=np.zeros((n,n),dtype=int);ii,jj=e.T
    R[ii,jj]=np.rint(grid*t).astype(int)
    R[jj,ii]=-R[ii,jj]
    return R


def oracle(A,p,lab,mean,K):
    n=len(p);M=abs(lab).max()
    weights=np.exp(np.arange(K+1)*np.log(mean)-mean-gammaln(np.arange(K+1)+1))
    f=[p[:,None]]
    lab=lab+M
    slices=[(i,j,int(lab[i,j])) for i in range(n) for j in range(n)]
    for k in range(K):
        q=f[-1]
        W=q.shape[1]
        h=np.zeros((n,W+2*M))
        for i,j,r in slices:
            h[j,r:r+W]+=A[i,j]*q[i]
        f.append(h)
    v=np.sign(np.arange(-M*K,M*K+1,dtype=float))
    b=np.tile(v*weights[-1],(n,1))
    dA=np.zeros((n,n))
    for k in range(K-1,-1,-1):
        q=f[k];W=q.shape[1]
        h=np.tile(v[(K-k)*M:(K+k)*M+1]*weights[k],(n,1))
        for i,j,r in slices:
            h[i]+=A[i,j]*b[j,r:r+W]
            dA[i,j]+=np.dot(q[i],b[j,r:r+W])
        b=h
    return p@b[:,0],dA,b[:,0]


def obj(y,env,lab,omega,K,penalty=True):
    n,e,co,L=env
    j=L@y[:len(co)]
    if j.min()<1.e-4:
        z=np.minimum(j-.01,0)
        return 1.+100*z@z,np.r_[200*(L.T@z),np.zeros(len(y)-len(co))]
    F,p,t,chain=mapping(y,env,True)
    W=F/p[:,None]/omega
    A=W+np.diag(1-W.sum(1))
    v,dA,dp=oracle(A,p,lab,x*omega,K)
    dA-=np.diag(dA).copy()[:,None]
    if penalty:
        neg=np.minimum(np.diag(A)-.002,0)
        v-=10*neg@neg
        dA+=20*neg[:,None]
    dF=dA/(p*omega)[:,None]
    dp=dp-(dF*F).sum(1)/p
    return 1-v,-chain(dF,dp)


def opt(n,seed,stages,y0=None,spread=.03,save=True):
    e,co,L,y=setup(n);env=(n,e,co,L)
    rng=np.random.default_rng(seed)
    if y0 is not None:y=np.array(y0,dtype=float)
    if spread>0:
        y[len(co):len(co)+len(e)]+=rng.normal(size=len(e))*spread
    st=time.monotonic();history=[]
    for grid,K,it in stages:
        F,p,t=mapping(y,env)
        lab=marks(env,t,grid);omega=max(1.08,round(max(F.sum(1)/p)+.025,3))
        f=lambda u:obj(u,env,lab,omega,K)
        init=f(y)[0]
        res=minimize(f,y,method='L-BFGS-B',jac=True,bounds=[(.025,5)]*len(co)+[(-1,1)]*len(e)+[(-.28,.28)]*n,options={'maxiter':it,'ftol':5.e-15,'gtol':1.e-11,'maxcor':25})
        y=res.x
        F,p,t,j,h=network(y,env)
        assert np.max(F.sum(1)/p)<omega
        print(n,seed,grid,K,res.nit,res.nfev,'%.10f'%init,'%.13f'%res.fun,'%.3f'%(time.monotonic()-st),flush=True)
        history.append(dict(seed=int(seed),grid=grid,cut=K,it=it,omega=omega,mark=lab.tolist(),y=y.tolist(),F=F.tolist(),p=p.tolist(),t=t.tolist(),j=j.tolist(),h=h.tolist(),B=float(res.fun)))
        if save:Path('run%d_%d.json'%(n,seed)).write_text(json.dumps(history,indent=2)+'\n')
    return y,history


if __name__=='__main__':
    n=int(sys.argv[1]);seed=int(sys.argv[2])
    opt(n,seed,[(38,14,35),(83,16,45),(174,18,50),(401,20,50)],spread=float(sys.argv[3]) if len(sys.argv)>3 else .03)
