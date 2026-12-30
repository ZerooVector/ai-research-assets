"""Optional floating proposal search. See 复核.md for the independent checks."""
import numpy as np
from scipy.optimize import minimize
from gap import circle
def fit(n,v,positions,initial=None,loop=4,hs=None,verbose=True):
    k=len(positions)
    j=np.arange(n)
    table=np.cos(2*np.pi*j/n)
    P=circle.lattice(v,n)
    cost=circle.penalty(v,v*j/n)
    def solve(idx,a):
        M=table[j[:,None]*idx%n]-1+cost[idx]
        base=np.maximum(1.,a)
        def val(z):
            V=P*np.exp(M@(z*base))
            return V.sum(),V@M*base
        s=minimize(val,a/base,jac=True,method='L-BFGS-B',bounds=[(0.,5000./b) for b in base],
            options=dict(maxiter=120,ftol=2.3e-16,gtol=1.e-12,maxls=35,maxcor=16))
        return s.fun,idx,s.x*base
    idx=np.array(positions,dtype=int)
    f,idx,a=solve(idx,np.ones(k) if initial is None else np.array(initial))
    if verbose:print(n,'start',f,idx,a,flush=True)
    for h in (hs or [n//128,n//256,n//512,n//1024,n//2048,n//4096,1]):
        if h==0:break
        for t in range(loop):
            delta=0.
            for i in range(k):
                old=f
                candidates=[(f,idx,a)]
                for step in [-2*h,-h,h,2*h]:
                    new=idx.copy();new[i]+=step
                    if 0<new[i]<n//2 and len(set(new))==k:
                        b=a.copy();b[i]*=(idx[i]/new[i])**2
                        candidates.append(solve(new,b))
                f,idx,a=min(candidates,key=lambda x:x[0])
                delta+=old-f
            if delta<1.e-13:break
        if verbose:print(n,h,f,idx,a,flush=True)
    return f,idx,a
if __name__=='__main__':
 for z,p in [([1,86,34,12,57],[39.608,3.21788,1.43,3.,.96474]),
             ([1,85,29,12,55],[41,3.12,1.5,3,1.1]),
             ([1,84,30],[244.,3.72,2.84]),
             ([3,80],[180,4.25])]:
    f,i,a=fit(2048,1.,np.array(z)*4,p,hs=[4,2,1])
    f,i,a=fit(8192,1.,4*i,a,hs=[3,1])
