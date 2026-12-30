from solsearch import *
from scipy.integrate import solve_ivp
def ctest(z):
 from numpy.polynomial import Legendre
 k=len(z)//2
 p=Legendre(np.column_stack((z[:k],np.zeros(k))).flatten());q=Legendre(np.column_stack((np.zeros(k),z[k:])).flatten())
 dp=p.deriv();dq=q.deriv()
 def F(x,r):
  a,b,u,v=p(x),q(x),dp(x),dq(x)
  m=1-a*a-b*b
  V=(u*u+v*v)/m+((a*u+b*v)/m)**2
  return [r[1],-V*r[0]]
 return solve_ivp(F,[0,1],[1.,0.],rtol=1.e-10,atol=1.e-12).y[:,-1]
def testlev(n,k,ng,slack,eps,prev=None,nit=450):
 b=Var(n,k,k,ng=ng,slack=slack)
 if prev is None:
  v=b.init([1.,18.3,29,60],T1(.96,.25),[0.])
 else:
  h,q,sg,u=prev
  v=np.r_[u[:4],u[4:q+4],np.zeros(k-q),u[q+4:2*q+4],np.zeros(k-q),u[2*q+4:2*q+4+h],np.zeros(n-h),u[2*q+4+h:2*q+4+2*h],np.zeros(n-h),u[-sg:],np.zeros(slack-sg)]
 r,a=b.solve(v,eps=eps,nit=nit)
 z=r[4:4+2*k]
 print('z(1)',ctest(z))
 fine=Var(n,k,k,ng=max(ng*2,456),slack=slack)
 print('check',fine.eval(r),'C',a['C'],flush=True)
 return n,k,slack,r
def tests():
 prev=None
 for n,k,ng,slack,eps in [(10,3,108,4,.006),(16,4,175,7,.003),(24,6,244,10,.001),(32,9,328,14,.0002),(40,12,410,17,.00005)]:
  prev=testlev(n,k,ng,slack,eps,prev,nit=500)
  print('solved',n,k,ng,slack,eps,prev[-1].tolist(),flush=True)
if __name__=='__main__':tests()
