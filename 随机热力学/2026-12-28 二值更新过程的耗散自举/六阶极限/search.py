"""Optional numerical proposals. The integer checks do not import this module."""
import numpy as np,scipy.optimize as so
K=512/729; L=256/81
def network_score(z,display=False):
    u,v,r,f,p=z # x1=-u,x2=v
    if u+v<=0: return -1
    x=np.array([-u,v])
    R=np.exp(r)
    d=np.array([1,R])
    y=1-x*x
    H=np.array([[ (1+v)/(1-u), -1],[-1,(1+u)/(1-v)]])*1.5*f/(u+v)
    H+=np.diag([3/y[0]*(1-f)*p,3/y[1]*(1-f)*(1-p)])
    if np.linalg.det(H)<=0:return -1
    A=H/np.sqrt(d[:,None]*d[None,:])
    w,V=np.linalg.eigh(A)
    t=V.T@(np.sqrt(d)*y)
    s=V.T@(np.sqrt(d)*y*x)
    h=abs(t*s).sum()
    cost=(t**2/w).sum()
    if display:print("d",d*h/9/cost,w*h**-1*9*cost,t*s)
    return K**2/(4*L)*h*h/cost

import mpmath as m
m.mp.dps=105
def score(u,v,p):
 a=1-p;U=1-u*u;V=1-v*v;x=(1-u)*(1-v)
 D=p*U-a*V;M=a*a*V+p*p*U+2*x*a*p
 G=D**2+4*x*x*a*p
 N=D*(a*u+p*v)+2*x*(v-u)*a*p
 return N**2/G*U*V/M
def grad(u,v,p):
 return m.diff(lambda z:score(z,v,p),u),m.diff(lambda z:score(u,z,p),v),m.diff(lambda z:score(u,v,z),p)

if __name__=="__main__":
    bounds=[(-.9999,.99999),(-.99999,.99999),(-11,11),(0,1),(0,1)]
    res=so.differential_evolution(lambda y:-network_score(y),bounds,seed=744,tol=1e-11)
    print("Two interiors with shunts",res.x,network_score(res.x,True),flush=True)

    z=m.findroot(grad,(.83086222,.65867783,.46012228))
    print(z)
    print(score(*z))
    print(score(*z)*256/2187)

    from pathlib import Path
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"临界六阶"))
    import insert
    seed=insert.solve([-.658678,.830863],[.23861,.935776]).x
    insert.report(insert.increment(seed,8))
