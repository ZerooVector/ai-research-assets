import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize
from numpy import sqrt
K=512/729
# use sources m=tot d u on [0,1] discretization. both sides; central half jump for odd, even insulated
class Test:
 def __init__(self,n):
  q=np.arange(n)/n
  self.x=x=1-(1-(q+.5/n))**1.4
  self.n=n
  self.u=1-x*x
  c=3/np.diff(np.r_[x,1])
  self.H=np.array([np.r_[0,-c[:-1]],c+np.r_[0,c[:-1]],-c])
  self.O=self.H.copy()
  self.O[1,0]+=3/x[0]
  # sensible initialization cumulative
  self.sc=np.diff(np.r_[0,(x[:-1]+x[1:])/2,1])/self.u
  self.p=self.sc*.4
 def eval(self,z,par,trace=False):
  # m= z *self.sc
  r,b,d,c=par
  g=r*b*(c-b)/(d-b)
  h=r*d*(c-d)/(d-b)
  k=(c-b)*(c-d)/(r*c)
  e=b*d/(r*c)
  x,u=self.x,self.u
  m=z*self.sc
  D=m/u
  def iv(shift,sign=0):
   H=(self.O if sign else self.H).copy()
   H[1]+=shift*D
   return solve_banded((1,1),H,m*x if sign else m,check_finite=False)
  f=iv(0)
  fY=iv(0,1)
  y=iv(b)
  v=iv(d)
  p=iv(c,1)
  t0=(r+x*x/r)*u
  val=m@(t0-9*f+e*x*fY-g*y+h*v-k*x*p)
  grad=t0-18*f+2*e*x*fY-g*y*(2-b*y/u)+h*v*(2-d*v/u)-k*p*(2*x-c*p/u)
  if trace:
   t=sqrt(h/g)*(1-d*v/u)/(1-b*y/u)
   tm=self.multnorm(t)
   return locals()
  return -val*K/2,-grad*self.sc*K/2
 def multnorm(self,t):
  # tridiagonal PSD
  def ok(lam):
   a=self.H[1]*(lam-t*t); b=self.H[0,1:]*(lam-t[1:]*t[:-1])
   r=a[0]
   for j in range(len(b)):
    if r<=0:return False
    r=a[j+1]-b[j]*b[j]/r
   return r>0
  lo=0;hi=4.
  for i in range(40):
   mid=(hi+lo)/2
   if ok(mid):hi=mid
   else:lo=mid
  return sqrt(hi)
 def solve(self,par,maxiter=1500,ini=None,trace=True):
  if ini is None:ini=self.p/self.sc
  s=minimize(self.eval,ini,args=(par,),method='L-BFGS-B',jac=True,bounds=[(0,None)]*self.n,options=dict(maxiter=maxiter,maxcor=30,ftol=2e-16,gtol=1e-11))
  v=self.eval(s.x,par,True)
  if trace:print('test',par,'value',-s.fun,'tm',v['tm'],'gap',self.x[s.x>1e-6].min(),'nit',s.nit,'maxm',v['m'].max(),flush=True)
  return v
if __name__=='__main__':
 p=Test(180)
 for par in [[1.32765,10.85,15.,15.000001],[1.25,13.,40,50],[1.,12.,30,41],[1.04,16,17,34],[1.04136,16.33465,17.33465,34.81108],[1.,14.,17,29],[.28,17.64,81.69,574.3]]:
  v=p.solve(par)
  print(np.c_[p.x,v['z'],v['t'],v['grad']][::20])
