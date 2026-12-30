"""Optional proposal code only. CPython 3.12, NumPy 2.5.5, SciPy 1.18.1.
ceiling.py is the separate rational proof.
"""
import numpy as np
from scipy.optimize import minimize
from numpy.polynomial.legendre import leggauss,legvander,legder,legval
K,L=512/729,256/81

def upper(rank,n=128,tau=0):
    x,w=leggauss(n)
    z=x*x
    u=1-z
    R=legvander(x,2*rank-2)[:,::2]
    T=np.array([legval(x,legder(row)) for row in np.eye(2*rank)[::2]]).T
    # independent parameters r,eta*9r=s, then P of f=u P
    def obj(t, pr=False):
        r,eta=t[:2];s=9*r*eta
        p=R@t[2:]
        dp=T@t[2:]
        f=u*p; df=u*dp-2*x*p
        h=u*(r+z/r-3/4*tau)-r*s*(2*f-s*p*f)
        dh=u*(2*x/r)-2*x*(r+z/r-3/4*tau)-r*s*(2*df-s*(dp*f+p*df))
        a=x*dh-h
        w1=w/(1-eta*z)
        C=(w1@a)/w1.sum()
        E=1.5*(w@(dh**2)+eta*(w1@((a-C)**2)))
        U=K**2/(16*L)*E+1.5*K*r*s/2*(w@(df**2))
        if pr:
            print('r,eta,s,C',r,eta,s,C)
            print(t[2:])
        return U
    def gr(t):
        y=np.eye(len(t))*1.e-20j
        return np.array([obj(t+v).imag*1e20 for v in y])
    return obj,gr

if __name__=="__main__":
    for k in [3,6,10,16]:
        F,J=upper(k)
        t0=np.r_[1.3276,.9084,.033,.024,np.zeros(k-2)]
        sol=minimize(F,t0,jac=J,method='L-BFGS-B',bounds=[(.6,1.9),(.1,.98)]+[(-.18,.15)]*k,
                     options=dict(maxcor=40,ftol=1.e-16,maxiter=1000,gtol=1.e-11))
        print(k,sol.fun,sol.message,np.linalg.norm(sol.jac))
        F(sol.x,True)

# Earlier relaxation on a symmetric grid. Its optimum alone does not
# imply a continuum bound. Only used to choose r, eta and the trial f.
from scipy.linalg import solve_banded
K,L=512/729,256/81

def problem(y):
    n=len(y)
    a=np.minimum(y[:,None],y)
    b=np.maximum(y[:,None],y)
    G=(1-b)/3
    GY=a*a*b*G
    u=1-y*y
    h=3/np.diff(np.r_[y,1])
    def grad(d,r,s,trace=False):
        # d is nu= mass (both sides) times u
        H=h+np.r_[0,h[:-1]]
        ab=np.array([np.r_[0,-h[:-1]],H+s*d/u,-h])
        f=solve_banded((1,1),ab,d)
        G0=G@d;G1=GY@d
        q0=G0@d
        q1=G1@d
        q=f@d
        v=(r+y*y/r)*u
        F=K/2*(v@d+s/r*q1-r*s*q)-L*q0
        g=K/2*(v+2*s/r*G1-r*s*(2*f-s*f*f/u))-2*L*G0
        gr=K/2*((1-y*y/r**2)*u@d-s/r**2*q1-s*q)
        gs=K/2*(q1/r-r*(q-s*(f*f/u)@d))
        if trace:return F,g,gr,gs,q0,q1,q,f
        return -F,-g
    def dual(t,trace=False):
        r,s=t
        sol=minimize(grad,np.ones(n)/(n*2),args=(r,s),jac=True,
                bounds=[(0,None)]*n,method='L-BFGS-B',options=dict(ftol=1e-16,maxiter=1800,gtol=1e-11,maxcor=30))
        d=sol.x
        F,g,gr,gs,*w=grad(d,r,s,True)
        if trace: return F,d,g,(gr,gs),w
        return F,np.array([gr,gs])
    return dual

def preliminary(n):
    f=problem(np.arange(n)/n)
    return minimize(f,[1.,6.],jac=True,bounds=[(.5,2),(0,14)],method="L-BFGS-B",
                    options=dict(ftol=1e-13,gtol=1e-11))
