from newpole import *
from scipy.special import roots_legendre
class Var:
 def __init__(self,n,nt1,nt2,ng=88,slack=4):
  self.nt1=nt1;self.nt2=nt2
  self.bound=B=Bound(n,[0.]*nt1,[0.]*nt2,ng,slack)
  self.ng=ng
  self.n=n
  self.dim=nt1+nt2
  x=B.x;u=B.u[:,None];xp=x[:,None]
  def dd(k):
   G,Gp,Gpp=design(x,k);return G,Gp,u*Gpp-4*xp*Gp-2*G
  G,Gp,O=dd(n+nt1+nt2+1)
  _,_,F1pp=dd(n)
  R,Rp,Rpp=design(x,n,1)
  F2pp=u*Rpp-4*xp*Rp-2*R
  self.T1,self.T1p=design(x,nt1)[:2]
  self.T2,self.T2p=design(x,nt2,1)[:2]
  h=[]
  pInv=np.linalg.pinv(O)
  Q=np.zeros_like(F1pp)
  for t in self.T1.T:h.append(pInv@np.hstack((t[:,None]*F1pp,Q)))
  for t in self.T2.T:h.append(pInv@np.hstack((Q,t[:,None]*F2pp)))
  self.S=np.array([G@v for v in h])
  self.Sp=np.array([Gp@v for v in h])
  self.Sd=u*self.Sp-2*xp*self.S
  # contraction eigenvalue L2, even. Integrated Legendre odd derivative, h1 normalized.
  v,w=roots_legendre(130)
  Rn=62
  from numpy.polynomial.legendre import legint
  v1,v1p=design(v,nt1)[:2]
  v2,v2p=design(v,nt2,1)[:2]
  Iv=np.eye(2*Rn)[1::2]*sqrt((4*np.arange(Rn)+3)/2)[:,None]
  W=legvander(v,2*Rn)
  Oprime=W[:,:-1]@Iv.T
  O=W@legint(Iv.T,axis=0,lbnd=-1)
  self.e1=np.asarray([np.sqrt(w)[:,None]*(a[:,None]*Oprime+b[:,None]*O) for a,b in zip(v1.T,v1p.T)])
  self.e2=np.asarray([np.sqrt(w)[:,None]*(a[:,None]*Oprime+b[:,None]*O) for a,b in zip(v2.T,v2p.T)])
 def build(self,z):
  k=self.nt1
  s=z[:k];t=z[k:]
  B=self.bound
  B.t1=self.T1@s;B.dt1=self.T1p@s;B.t2=self.T2@t;B.dt2=self.T2p@t
  B.W=np.tensordot(z,self.S,1)
  B.Wp=np.tensordot(z,self.Sp,1)
  B.Sp=np.tensordot(z,self.Sd,1)
  return B
 def contract(self,z):
  k=self.nt1
  A=np.tensordot(z[:k],self.e1,1);B=np.tensordot(z[k:],self.e2,1)
  w,V=np.linalg.eigh(A.T@A+B.T@B)
  v=V[:,-1]
  return w[-1],2*np.r_[(self.e1@v)@(A@v),(self.e2@v)@(B@v)]
 def decode(self,x):
  r,b,d,c=x[:4]
  b=exp(b);d=b+exp(d);c=d+exp(c)
  return [b*d/(9*c*r),b,d,c]
 def encode(self,par):
  r,b,d,c=par
  return np.r_[b*d/(9*r*c),np.log([b,d-b,c-d])]
 def eval(self,v):
  par=self.decode(v); z=v[4:4+self.dim]; Z=v[4+self.dim:]
  B=self.build(z)
  w=B.eval(Z,par,True)
  return w['v']
 def grad(self,v):
  par=self.decode(v); z=v[4:4+self.dim]; Z=v[4+self.dim:]
  B=self.build(z)
  val,g=B.grad(Z,par)
  h=4+self.dim
  dv=np.eye(len(v))[:h]*1.e-20j
  return 100*(val-.053),100*np.r_[[self.eval(v+a).imag*1.e20 for a in dv],g]
 def init(self,par,t1,t2):
  z=np.r_[t1,np.zeros(self.nt1-len(t1)),t2,np.zeros(self.nt2-len(t2))]
  B=self.build(z)
  Z,t=B.solve(par)
  return np.r_[self.encode(par),z,Z]
 def solve(self,v,eps=.005,prt=True,nit=600):
  l=4+self.dim
  def cv(v):
   z=v[4:l]
   return 1-eps-self.contract(z)[0]
  def cg(v):
   z=v[4:l]
   return np.r_[np.zeros(4),-self.contract(z)[1],np.zeros(len(v)-l)]
  def floor(v):
   r,b,d,c=self.decode(v)
   B=self.build(v[4:l])
   return np.r_[1.-(b*B.t1**2+c*B.t2**2)/d-.01,
                 .999-B.t1**2-B.t2**2]
  def jfloor(v):
   return np.hstack((np.array([floor(v+a).imag*1.e20 for a in np.eye(len(v))[:l]*1.e-20j]).T,np.zeros((2*self.ng,len(v)-l))))
  res=minimize(self.grad,v,jac=True,method='SLSQP',bounds=[(.70,.99935),(2,3.5),(1,5.5),(1.6,7)]+[(None,None)]*(len(v)-4),constraints=[dict(type='ineq',fun=cv,jac=cg),dict(type='ineq',fun=floor,jac=jfloor)],options=dict(maxiter=nit,ftol=2.e-13))
  z=res.x[4:l];par=self.decode(res.x);B=self.build(z)
  a=B.eval(res.x[l:],par,True)
  if prt:
   print('sol',res.message,res.fun/100+.053,res.nit,'eta',res.x[0],'par',np.array(par),'dc',a['D'].min(),'contraction',self.contract(z)[0],'max t',max(np.sqrt(B.t1**2+B.t2**2)),flush=True)
   print('z',z,flush=True)
  return res.x,a
if __name__=='__main__':
 np.set_printoptions(precision=14)
 for k in [2,3,5,7]:
  b=Var(10,k,k,ng=84,slack=4)
  pars=[[1.,18.3,29,60],[.691264,20.21926,40,130],[.28,17.51695,82,570]]
  for par in pars:
   v=b.init(par,T1(.960,.25),[.0])
   r,a=b.solve(v,eps=.006)
   print('full',r.tolist(),flush=True)
