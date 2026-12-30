"""Candidate affine supports for a three-phase renewal process, not a proof."""
import numpy as np
from scipy.optimize import linprog

a=19/21
L=(-1-np.sqrt(1-a*a))/a
R=(-1+np.sqrt(1-a*a))/a
U=1/a

def G(y):
    return -2*y-a*(1+y*y)

def H(y):
    return 1/y-1-np.log(y)

def oneway(x,A,B,y):
    p=G(y)/(x-y)
    t=1-a*y
    pol=B+(y-x)*A
    l=np.zeros_like(y)
    h=t+p
    for _ in range(54):
        r=(l+h)*.5
        choose=H(r/t)-H((p+t-r)/p)>pol
        l=np.where(choose,r,l)
        h=np.where(choose,h,r)
    j=r-t
    return G(y)+(y-x)*j,j,-y,j*(np.log(r/t)-np.log1p(-j/p))

def worst(x,A,B,y):
    l,h=0.,10000.
    for _ in range(58):
        u=(l+h)*.5
        if H(u)>B:
            l=u
        else:
            h=u
    j=(u-1)*(1-a*x)
    return np.array([[G(x),j,-x,j*np.log(u)],*zip(*oneway(x,A,B,y))])

def supports(x,N=300,eps=1e-10):
    k=1e-9
    y=np.unique(np.r_[np.linspace(L+k,min(x,R)-k,N),np.linspace(max(x,a)+k,U-k,N)])
    y=y[(y>L)&(y<U)&(y!=x)&(G(y)/(x-y)>0)]
    A,B,m=-17,16,46
    C=[]
    for i in range(65):
        mat=worst(x,A,B,y)
        score=mat @ np.array([A,B,m,1])
        idx=np.r_[0,np.where((score[1:]<=np.r_[1e50,score[1:-1]]) & (score[1:]<=np.r_[score[2:],1e50]))[0]+1]
        C.extend(mat[idx])
        c=np.array(C)
        prob=linprog([0,0,0,-1],np.c_[-c[:,:3],np.ones(len(c))],c[:,3],bounds=[(-100,100),(-10,100),(-200,200),(-200,200)],options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
        if prob.x is None:break
        if prob.x[-1]<=score.min()+eps:
            break
        A,B,m,K=prob.x
    return A,B,m,K,score.min(),i

if __name__=='__main__':
    for x in np.r_[np.linspace(L+.0001,U-.0001,24),[-.517300475]]:
        print('%.7f'%x, (lambda A,B,m,k,l,n: 'A %10.6f B %10.6f m %10.6f k %.12f check %.12f step %2d'%(A,B,m,k*.35,l*.35,n))(*supports(float(x),601,3e-9)),flush=True)
