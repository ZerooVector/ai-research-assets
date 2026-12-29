"""Optional diagnostic. Floating trial directions never enter the proof."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar,brentq
def pars(g,d=.6,p=None):
 if p is None: p=g+1
 s=np.sqrt(1-d*d);x=np.arctanh(d);y=np.arctanh(d/g);W=g*g-d*d; h=g+1
 B=p/W-y/d;D=1/s**2+x/d-B;J=p*h/W-1;E=p*g/W-1
 A=1/s**2-(x-d)/d**3+B/d**2
 S=J*d/s+E*s/d
 return D*s*s,J,J**2*d*d/(D*s*s),A,S,(D*s*s*(p-g)-J**2*d*d,A*(p-g)-S*S)
def local(g,d=.6):
 f=minimize_scalar(lambda c:-min(pars(g,d,g+c)[-1]),bounds=(0,100),method='bounded')
 return f.x,-f.fun


from scipy.optimize import minimize
def block(g,d,L,N,p=None):
 if p is None:p=g+1
 s=np.sqrt(1-d*d); W=g*g-d*d; R,J,l,A,S,_=pars(g,d,p)
 a=1-d;b=1+d;f=g-d;t=g+d; k=1/(s*d)
 c=p-g
 D=R+(L-N)*s*s
 v=np.array([J*d+(L*a-N*s*s)*f,J*d-(L*b-N*s*s)*t])
 M=np.array([[c,-L*W],[-L*W,c]])
 B=M-np.diag([N*a*f*f,N*b*t*t])-np.outer(v,v)/(2*D)
 y=np.array([S+(-L*a+N*s*s)*k*f,S+(-L*b+N*s*s)*k*t])
 C=2*A+2*(N-L)/d**2
 H=M+np.diag([N*a*f*f,N*b*t*t])-np.outer(y,y)/C
 return B,H,D,C
def test(g,d,p=None):
 def obj(params):
  b,h,r,c=block(g,d,*params,p)
  return -min(*np.linalg.eigvalsh(h),*np.linalg.eigvalsh(b),r,c)
 z=minimize(obj,[0,0],method='Nelder-Mead',tol=1e-12)
 return z.x,-z.fun
def gs(d):return brentq(lambda g:((1-d*d)*((np.arctanh(d)+np.arctanh(d/g))/d-g/(g*g-d*d)))**2+4*d*d*(1+g)*(g+d*d)/(g*g-d*d)**2-1,d+.000001,6)

def value(g,d,L,N,p):
 s=np.sqrt(1-d*d); W=g*g-d*d; R,J,l,A,S,_=pars(g,d,p)
 a=1-d;b=1+d;f=g-d;t=g+d; k=1/(s*d);rho=d*d
 P=p/W; E=g*P-1; y=np.arctanh(d/g); omg=np.sqrt(W)
 ext=p-g
 B0=R/s**2-rho/s**2
 def fx(Y):
  m=np.maximum(a,np.minimum(b,Y))
  j=1/(g+1-m); v=(Y-m)*j
  xi=np.log((g+1-m)/omg)
  H=R+J*(np.where(Y>b,d*v,np.where(Y<a,-d*v,omg*np.cosh(xi)-g)))
  A=-p/omg*np.sinh(xi)+xi+E*v
  B=B0+P*(omg*np.cosh(xi)-g)+d*P*abs(v)-ext*v*v/2
  return H,A,B
 def pair(X,Y):
  H,A,B=fx(np.array([X,Y]))
  C=sum(H)+L*(X*Y+s*s)-N*s*s*(X+Y)
  G=sum(B)+L*(X+Y)
  V=A[1]-A[0]+L*(X-Y)
  return C,G,V
 def calc(v,aux=False):
  X,Y,R,T=v
  C,G,V=pair(X,Y)
  D,K,Q=pair(R,T)
  if min(C,D)<=0:return min(C,D)-1
  # x,y at the source, then high,low at the target (R,T)
  P0=(G+K-N*(X*T+Y*R+2*s*s))/4
  Q0=(V-Q-N*(X*T-Y*R))/4
  H0=np.sqrt(C*D)/(2*s)
  # c atanh(c) + z H - c Q -P, with both signs allowed
  sol=lambda m:np.arcsinh(m)+m*np.hypot(1,m)-H0*m-abs(Q0)
  m=brentq(sol,0,H0+np.sqrt(abs(Q0))+1,xtol=1e-14) if abs(Q0)>0 else np.sqrt(max((H0-2),0))
  if abs(Q0)==0 and H0>2:m=brentq(sol,1e-7,H0+1)
  M=np.hypot(1,m)
  F=H0*M-m*m-P0
  return (F,m/M*np.sign(Q0),H0,P0,Q0,C,D) if aux else F
 return pair,calc
def diag(g,d,L,N,p):
 pair,func=value(g,d,L,N,p)
 a=1-d;b=1+d;h=g+1;c=2*h-(1-d*d)
 l=p-h
 bot=-c/l if l>0 else -100
 top=2*h+l
 print('g p',g,p,'L,N',L,N,'lims',bot,top,'ref',func([a,b,b,a],True))
 print('corners', [func([x,y,y,x]) for x,y in [(bot,top),(bot,bot),(top,top),(a,top),(b,bot)]])
 print('B,H',list(map(np.linalg.eigvalsh,block(g,d,L,N,p)[:2])))
 print('low',[(Y,func([2-Y,Y,Y,2-Y])) for Y in (1,1.1,1.3,1.55,1.59,1.6001,1.7,1.9)])

from scipy.optimize import differential_evolution
def run(g,d,l=0,L=None,N=None):
 p=g+1+l
 if L is None:(L,N),opt=test(g,d,p)
 else:opt=min(np.linalg.eigvalsh(t)[0] for t in block(g,d,L,N,p)[:2])
 print('start',d,g,l, L,N,'worst eigen',opt)
 pair,func=value(g,d,L,N,p)
 a=1-d;b=1+d
 grid=[(a,b,b,a),(.98,1.02,1.02,.98),(b,b,b,b),(a,a,a,a),(b,a,b,a)]
 grid+=[(a+sign*z,b-z,b+sign*z,a-z) for z in (.03,.25,.6,1,2) for sign in (-1,1)]
 bound=[(-4,2*(1+g)+l)]*4
 vals=[minimize(func,x,method='L-BFGS-B',bounds=bound,options={'ftol':1e-14,'gtol':1e-10,'maxiter':100}) for x in grid]
 opt=min(vals,key=lambda a:a.fun)
 print('best',opt.fun,opt.x)
 return opt

def collect():
 out=[]
 for g in [2.61,2.65,2.7,2.75,2.8]:
  for f in [0,.1]:
   coeff,margin=test(g,.6,g+1+f)
   sol=run(g,.6,f,*coeff)
   out.append(dict(g=g,drive_shift=f,coeff=coeff.tolist(),curvature=margin,
    heuristic=float(sol.fun),arg=sol.x.tolist(),status=int(sol.status)))
 for g in [2.61,2.65,2.7,2.75]:
  for L,N in [(.028,.044),(.02,.035),(.015,.03),(.03,.046)]:
   b,h,_,_=block(g,.6,L,N)
   pair,func=value(g,.6,L,N,g+1)
   sol=differential_evolution(func,[(-4,7.2)]*4,maxiter=40,popsize=8,seed=2,tol=.00001)
   out.append(dict(g=g,coeff=[L,N],curvature=min(np.linalg.eigvalsh(b)[0],np.linalg.eigvalsh(h)[0]),
     heuristic=float(sol.fun),arg=sol.x.tolist(),success=bool(sol.success),message=str(sol.message)))
 return out


if __name__=="__main__":
 data=collect()
 if sys.argv[1:]==["--write"]:
  Path(__file__).with_suffix(".json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
 print(len(data),"diagnostics, including unverified and failed candidates")
