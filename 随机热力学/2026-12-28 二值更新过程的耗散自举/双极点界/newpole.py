import numpy as np
from numpy.polynomial.legendre import legvander,leggauss,legder,legval
from scipy.optimize import minimize
from dh import Test,K
from numpy import sqrt,exp,tanh
def design(x,n,parity=0):
 L=legvander(x,2*n-1)[:,parity::2]
 T=np.array([legval(x,legder(e)) for e in np.eye(2*n)[parity::2]]).T
 O=np.array([legval(x,legder(e,2)) for e in np.eye(2*n)[parity::2]]).T
 return L,T,O
class Bound:
 def __init__(self,n,T1,T2=(),ng=110,slack=4):
  self.n=n
  x,w=leggauss(ng)
  self.w=w;self.x=x
  self.u=1-x*x
  self.slack=slack
  R,Rp,Rpp=design(x,n)
  Q,Qp,Qpp=design(x,n,1)
  u=self.u[:,None];xp=x[:,None]
  self.R=R; self.Rp=Rp; self.Q=Q; self.Qp=Qp
  T1,T2=map(np.asarray,(T1,T2))
  if len(T2)==0:T2=np.zeros(1)
  base=legvander(x,max(len(T1)*2-2,len(T2)*2-1))
  T=np.array([legval(x,legder(e)) for e in np.eye(base.shape[1])]).T
  self.t1=t1=base[:,::2]@T1;self.t2=t2=base[:,1::2]@T2
  self.dt1=T[:,::2]@T1;self.dt2=T[:,1::2]@T2
  self.F1=u*R;self.F1p=u*Rp-2*xp*R
  self.F2=u*Q;self.F2p=u*Qp-2*xp*Q
  F1pp=u*Rpp-4*xp*Rp-2*R
  F2pp=u*Qpp-4*xp*Qp-2*Q
  # S''=T1*F1''+T2*F2'', recover S=(1-x^2)P
  H=np.hstack((t1[:,None]*F1pp,t2[:,None]*F2pp))
  G,Gp,Gpp=design(x,n+len(T1)+len(T2)+1)
  P=np.linalg.lstsq(u*Gpp-4*xp*Gp-2*G,H,rcond=1.e-13)[0]
  assert np.max(abs((u*Gpp-4*xp*Gp-2*G)@P-H))<3e-8
  self.W=G@P;self.Wp=Gp@P;self.Sp=u*self.Wp-2*xp*self.W
  if slack>0:
   # slack: square of even polynomial (u^k * legendre)
   k=6
   self.sl=(u**k)*R[:,:slack]
   self.slp=(u**k)*Rp[:,:slack]-2*k*(u**(k-1))*xp*R[:,:slack]
  else:self.sl=R[:,:0];self.slp=Rp[:,:0]
 def initial(self,par):
  test=Test(200);v=test.solve(par,trace=False)
  qr=design(test.x,self.n)[0]
  qq=design(test.x,self.n,1)[0]
  y=np.linalg.lstsq(qr,sqrt(v['g'])*v['y']/test.u,rcond=None)[0]
  p=np.linalg.lstsq(qq,sqrt(v['k'])*v['p']/test.u,rcond=None)[0]
  sl=np.linalg.lstsq(((test.u**6)[:,None]*qr)[:,:self.slack],sqrt(np.maximum(0,-v['grad']/test.u)),rcond=None)[0]
  return np.r_[y,p,sl]
 def eval(self,Z,par,trace=False):
  r,b,d,c=par
  x=self.x;u=self.u;w=self.w
  g=sqrt(r*b*(c-b)/(d-b))
  h=sqrt(r*d*(c-d)/(d-b))
  k=sqrt((c-b)*(c-d)/(r*c))
  eta=b*d/(9*r*c)
  t1,t2,dt1,dt2=self.t1,self.t2,self.dt1,self.dt2
  D=d-b*t1*t1-c*t2*t2
  Dp=-2*(b*t1*dt1+c*t2*dt2)
  n=self.n
  a=Z[:n];q=Z[n:2*n];coeff=Z[:2*n];csl=Z[2*n:]
  f=self.R@a;fp=self.Rp@a
  p=self.Q@q;pp=self.Qp@q
  s=self.W@coeff;sp=self.Wp@coeff
  sl=self.sl@csl;slp=self.slp@csl
  # evaluate at maximizer S (residual D term)
  e0=g-b*f;e1=k*x-c*p;e2=h-d*s
  l=e2-e0*t1-e1*t2;lp=-d*sp+b*fp*t1-e0*dt1+(c*pp-k)*t2-e1*dt2
  A=r+x*x/r-2*g*f-2*k*x*p+b*f*f+c*p*p+2*h*s-d*s*s+l*l/D+sl*sl
  Ap=2*x/r-2*e0*fp-2*(e1*pp+k*p)+2*e2*sp+2*l*lp/D-l*l*Dp/D**2+2*sl*slp
  G=u*A/6; Gp=(u*Ap-2*x*A)/6
  G1=self.F1p@a;G2=self.F2p@q;G3=self.Sp@coeff
  P=x*Gp-G
  ww=w/(1-eta*x*x)
  C=ww@P/ww.sum()
  v=.75*K*(w@(Gp**2+G1**2+G2**2-G3**2)+eta*(ww@(P-C)**2))
  if trace:return locals()
  return v
 def grad(self,Z,par):
  t=self.eval(Z,par,True)
  dA=t['w']*t['Gp'];dB=t['eta']*t['ww']*(t['P']-t['C'])
  # gradients /1.5K wrt A,Ap
  x=self.x;m=dA+x*dB
  C1=(-2*x*m-self.u*dB)/6
  C2=self.u*m/6
  r,b,d,c=par
  t1,t2,dt1,dt2=self.t1,self.t2,self.dt1,self.dt2
  l=t['l'];lp=t['lp'];D=t['D'];Dp=t['Dp']
  L1=C1*2*l/D+C2*(2*lp/D-2*l*Dp/D**2)
  L2=2*C2*l/D
  df=-2*C1*t['e0']+2*b*C2*t['fp']+b*(L1*t1+L2*dt1)
  dfp=-2*C2*t['e0']+b*L2*t1
  dp=-2*C1*t['e1']+2*C2*(c*t['pp']-t['k'])+c*(L1*t2+L2*dt2)
  dpp=-2*C2*t['e1']+c*L2*t2
  ds=2*C1*t['e2']-2*d*C2*t['sp']-d*L1
  dsp=2*C2*t['e2']-d*L2
  sl=2*self.sl.T@(C1*t['sl']+C2*t['slp'])+2*self.slp.T@(C2*t['sl'])
  ga=self.R.T@df+self.Rp.T@dfp+self.F1p.T@(self.w*t['G1'])
  gq=self.Q.T@dp+self.Qp.T@dpp+self.F2p.T@(self.w*t['G2'])
  both=self.W.T@ds+self.Wp.T@dsp-self.Sp.T@(self.w*t['G3'])
  return t['v'],1.5*K*np.r_[np.r_[ga,gq]+both,sl]
 def solve(self,par,initial=None,nit=600,prt=True):
  if initial is None:initial=self.initial(par)
  opt=minimize(self.grad,initial,args=(par,),method="BFGS",jac=True,options=dict(maxiter=nit,gtol=1e-10))
  t=self.eval(opt.x,par,True)
  if prt: print('result',par,opt.fun,opt.nit,np.linalg.norm(opt.jac),'C',t['C'],'D',t['D'].min(),flush=True)
  return opt.x,t
def T1(a,b):return [a-b/3,-2*b/3]
if __name__=='__main__':
 for par in [[1.,18.3,29,60],[.88,20,32,82],[.78,20,35,100],[.691264,20.21926,40,130],[.28,17.51695,82,570]]:
  for a,b in [(.92,.38),(.958,.30),(.90,.50),(.96,.25),(.9,.1)]:
   obj=Bound(12,T1(a,b))
   Z=obj.initial(par)
   test=obj.grad(Z,par)
   tg=np.array([1.e20*obj.eval(Z+v,par).imag for v in 1e-20j*np.eye(len(Z))])
   assert np.max(abs(test[1]-tg))<1e-8
   print(a,b,end=' ')
   X,t=obj.solve(par,Z)
