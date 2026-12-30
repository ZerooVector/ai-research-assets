"""Earlier tangency search. Constant cross traffic only.
NumPy 2.5.5 and SciPy 1.18.1. No certification role.
"""
import numpy as np
from scipy.optimize import differential_evolution
def support(a,h,z):
 x=a*a
 w=z+1
 b=w+h
 d=w*b+x
 A=a*np.arctanh(a)*4
 I=2*a*np.arctanh(2*a/h)
 F=A+I
 Fu=-4*x/(1-x)
 Fx=F/(2*x)+2/(1-x)+2*h/(h*h-4*x)
 Fh=-4*x/(h*h-4*x)
 L=-4*d*d/(h*h-4*x)
 R=F/(2*x)+2/(1-x)+(2*h-4*b)/(h*h-4*x)
 U=Fu-4*(b*b-x)/(h*h-4*x)+2*R
 c=F-U+R*(1-x)-L*b/d
 return c,U,R,L
def gap(a,h,z):
 c,U,R,L=support(a,h,z)
 def fun(v):
    u,y,q=v
    x=(u*y)**2
    k=2*u*y/q
    F=4*u*y*np.arctanh(y)+2*u*y*np.arctanh(q)
    G=1/(z+u+x/(z+u+k))
    return F-(c+U*u-R*(u*u-x)+L*G)
 return fun
def test(a,h,z):
 c,U,R,L=support(a,h,z)
 fun=gap(a,h,z)
 y=differential_evolution(fun,[(.01,20),(1e-8,.99999),(1.e-8,.99999)],seed=0,tol=1e-7,maxiter=140)
 print((a,h,z),"R",round(R,4),"G",round(y.fun,8),y.x,flush=True)

if __name__ == "__main__":
    for a,h in [(.01,3),(.2,3),(.6,3),(19/21,2),(.5,4)]:
        for z in [0,.05,.3,1]:
            test(a,h,z)
