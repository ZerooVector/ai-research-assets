"""Optional floating proposal search. See 复核.md for the independent checks."""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import solve
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from arith import UPSTREAM
sys.path.insert(0,str(UPSTREAM))
import circle
def problem(N=1024,v=1.,J=144):
 M=N//2
 u=np.arange(M+1)*v/N
 c=circle.penalty(v,u)
 g=circle.lattice(v,N)
 q=2*np.pi*np.arange(J+1)/v
 P=2*np.tanh(v/2)/v/(1+q*q)
 grid=np.arange(65537)*(v/131072)
 price=circle.penalty(v,grid)
 def trial(bans=None,trace=False):
  A=np.ones(M+1,bool);A[0]=False
  for l,r in bans or []: A[(u>l)&(u<r)]=False
  support=np.where(A)[0]
  y=2*np.exp(-u[support])/support
  y[u[support]>.34*v]=0
  def eval_at(y):
    a=np.zeros(N);a[support]=y
    psi=np.fft.fft(a).real-a.sum()
    p=g*np.exp(psi)
    val=np.log(p.sum())+c[support]@y
    p/=p.sum()
    Y=np.fft.fft(p).real
    return val,Y[support]-1+c[support],Y,p
  for n in range(140):
    val,d,Y,p=eval_at(y)
    active=np.where(y>0)[0]
    gap=max(-min(d),max(abs(d[active]),default=0))
    if gap<6e-12:break
    pick=(d<-.5e-12)&(d<=np.r_[np.inf,d[:-1]])&(d<=np.r_[d[1:],np.inf])
    S=np.union1d(active,np.flatnonzero(pick))
    U=support[S]
    H=(.5*(Y[np.add.outer(U,U)%N]+Y[np.subtract.outer(U,U)%N])-np.outer(Y[U],Y[U]))
    rhs=H@y[S]-d[S]
    I=np.arange(len(S))
    while True:
        z=solve(H[np.ix_(I,I)],rhs[I],assume_a='pos',check_finite=False)
        if min(z)>=0:break
        I=np.delete(I,np.argmin(z)) if min(z)<-1e-10 and len(I)<=10 else I[z>0]
    w=np.zeros_like(y);w[S[I]]=z
    b=(w-y)@d
    for j in range(30):
        yy=y+2**(-j)*(w-y)
        if eval_at(yy)[0]<val+0.01*2**(-j)*b+8e-15:
            y=yy;break
    else:break
  a=P*p[:J+1]/g[:J+1]
  a[1:]*=2;a[0]=1-a[1:].sum()
  Z=1-np.fft.rfft(np.r_[a,np.zeros(131072-len(a))]).real
  Z[:8]=2*(np.sin(np.outer(grid[:8],q)/2)**2)@a
  lower=np.exp(-a@np.log(a/np.r_[P[0],P[1:]*2]))
  neg=np.where(price<Z)[0];lo,hi=(None,None) if len(neg)==0 else (grid[min(neg)],grid[max(neg)])
  if trace:print('ban',bans,'val',np.exp(val),lower,'viol',lo,hi, 'min',min(price-Z), 'n',len(active),n,gap)
  return lower,(lo,hi),a,np.exp(val),u[support[active]],y[active]
 return trial

if __name__=='__main__':
 f=problem(1024)
 f([],True)
 for i in range(5):
    l,r=[(-.1,.025),(.025,.06),(.06,.1),(.1,.14),(.14,.25)][i]
    f([(l,r)],True)
 for i in range(5):
    l,r=[(-.01,.02),(.02,.05),(.05,.09),(.09,.14),(.14,.4)][i]
    f([(l,r)],True)
