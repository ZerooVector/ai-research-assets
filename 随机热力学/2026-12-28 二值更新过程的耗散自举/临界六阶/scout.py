"""Optional double-precision discovery scripts, never used as certificates.
CPython 3.12, NumPy 2.5.5, SciPy 1.18.1. See bimodal.py for exact inputs.
"""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import differential_evolution

def spectrum(y,c):
    y=np.array(y)
    c=np.array(c)
    grid=np.r_[-1,y,1]
    dx=np.diff(grid)
    m=1.5/dx
    t=np.diag((m[1:]+m[:-1])/c)
    u=m[1:-1]/np.sqrt(c[1:]*c[:-1])
    L=t-np.diag(u,1)-np.diag(u,-1)
    ev,rot=eigh(L)
    return ev,rot

def vals(w):
    n=len(w)//2
    y,c=w[:n],w[n:]
    eig,R=spectrum(y,c)
    v=(1-y*y)*np.sqrt(c)
    u=R.T@v
    r=R.T@(y*v)
    linear=512/729*np.sum(np.abs(r*u))
    loss=256/81*np.sum(u*u/eig)
    return linear-loss,linear,loss,u*r
def show(w):
 v=vals(w)
 print(w,v)

def target(t):
 n=(len(t)+1)//2
 z=np.sort(t[:n])
 if np.min(np.diff(z))<1e-8:return 1
 ratio=np.r_[1,np.exp(t[n:])]
 _,u,v,_=vals(np.r_[z,ratio])
 return -u**2/(4*v)
if __name__ == '__main__':
 for n in [2,3,4,5]:
  sol=differential_evolution(target,[(-.998,.998)]*n+[(-5,5)]*(n-1),maxiter=160,popsize=12,tol=1e-8,rng=109)
  y=np.sort(sol.x[:n])
  c=np.r_[1,np.exp(sol.x[n:])]
  _,u,v,rx=vals(np.r_[y,c])
  print(n,-sol.fun,y,c*u/(2*v),rx,flush=True)


def app(y,m0,code,a,h=3,failed=False):
    y=np.asarray(y)
    ma=np.asarray(m0)*a
    s=a/(h/2+np.sqrt(h*h/4-a*a))
    g=np.sqrt(h*h-4*a*a)
    R=1-ma.sum()
    c=-np.dot(ma,y)/R
    d=(1-(ma*y*y).sum())/R
    t3=-np.dot(ma,y**3)/R
    T=(t3-c*d)/(d-c*c)
    width=np.sqrt(T*T+4*(d-c*T))
    l,r=(T-width)/2,(T+width)/2
    u=(r-c)/width*R
    x=np.r_[l,y,r]
    p=np.r_[u,ma,R-u]
    C=-np.cumsum(p*x)[:-1]*g/np.diff(x)
    L=(np.diag(C,1)+np.diag(C,-1)-np.diag(np.r_[0,C]+np.r_[C,0]))/p[:,None]
    E,V=eigh(-np.sqrt(p[:,None]/p[None,:])*L)
    V=V[:,2:]/np.sqrt(p[:,None])
    vt=(V.T@(p*(x*x-1)))*((1+1/h**2) if failed else (1+1/h)**2)*a*a/E[2:]
    b=1-s*x+V@(vt*(code>0))
    c=1+s*x+V@(vt*(code<0))
    pi=p*b*c/(1-s*s)
    t=1+s*a-(L@b)/b
    r=1+s*a-(L@c)/c
    # compute S
    S=(L-(1+s*a)*np.eye(len(p)))*b[None,:]/b[:,None]
    w=C/(1-s*s)
    P=w*c[:-1]*b[1:]
    N=w*c[1:]*b[:-1]
    F=(pi*(t-r)*np.log(t/r)).sum()+((P-N)*np.log(P/N)).sum()
    F2=4*a*np.arctanh(a)+2*a*np.arctanh(2*a/h)
    return (F2-F)/a**6,t,r,pi,b,c,V

if __name__ == "__main__":
    for a in (.1, .01, .005, .001):
        for failed in (False, True):
            guess = app([-2/3, 5/6], [.25, 1], np.array([1, -1]), a, failed=failed)
            print("Unreliable float subtraction:", a, failed, guess[0])
