"""Exploratory calculations only. No output is used for interval acceptance.

mpmath 1.3.0, NumPy 2.5.5, SciPy 1.18.1. Run with one BLAS thread.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))


def equal_endpoints():
    from mpmath import mp as w
    w.dps=75
    R=w.mpf
    q=R('.65');n=R('.05568');d=R('.6');z=d*d;s=R('.8');r=s*s;g=R('2.4')
    a=1-d;b=1+d;f=g-d;t=g+d;W=f*t;h=1+g;X=(w.atanh(d)+w.atanh(d/g))/d;U=2*z*X
    P=(g+q)/W; J=h*P-1+n*r;D=1+r*(X-P-n);lam=q-1;beta=n*W;B=(2*h+lam)/(1-beta);K=2*h-r+beta*r+lam*B
    Y=z*J+r*(g*P-1+n*(g-z));print(w.nstr(Y/(2*(2-D)),24),w.nstr(J*d/D/21,24))
    def ex(k,x,tau):
      vv=1+x*R('.017')
      y=x*R('.79')
      c=(d*(1+y*y)+2*y)/(1+y*y+2*d*y)
      # choose l rational, giving r'=r vv^2/l
      ell=a*vv*(1-y)/(1+y)
      el2=b*vv*(1+y)/(1-y)
      pp=r*((1-tau*vv**k)/(1-tau))**(R(2)/k)
      u=(1-tau*ell)/(1-tau);v=(1-tau*el2)/(1-tau)
      G=w.sqrt(u*u-u*pp/v)
      plus=[u-G,ell,u+G]
      minus=[pp/(u+G),el2,pp/(u-G)]
      p=[(1-tau)/2,tau,(1-tau)/2]
      def coord(mid,r1,r2,r3):
        t1=(1-tau*mid)/p[0]
        t2=(r-tau*mid*r2)/p[0]
        xx=(t2-r3*t1)/(r1-r3)
        return [xx,mid,t1-xx]
      high=b+f*x
      low=h-W/(h-high)
      xp=coord(low,*minus[::-1])
      xm=coord(high,*plus[::-1])
      score=0
      def cost(f,k):return (f-k)*w.log(f/k)
      ss=[]
      for i in range(3):score+=cost(p[i]*plus[i],p[i]*minus[2-i])/2
      for ox,ot,u,rv in [(xp,xm,plus,minus),(xm,xp,minus,plus)]:
        fl=0;v=0
        for i in range(2):
          fl+=p[i]*(rv[2-i]-u[i])
          dX=ox[i+1]-ox[i]
          F=(v+p[i]*(K-lam*(B-ox[i])-(B-ox[i])*u[i]+beta*u[i]*(B-ot[2-i])))/dX
          N=F-fl
          v=N*dX
          ss.extend([F,N])
          score+=cost(F,N)/2
      return (U-score,min(ss),max(ss),low,high,ell,el2)
    for x0 in ('1e-2','1e-3','3e-4','1e-4','3e-5','1e-5'):
     for tt in ['1e-3','1e-4','1e-5','1e-6','1e-8']:
      print(x0,tt,*[w.nstr(v,12) for v in ex(22,-R(x0),R(tt))[:3]])


def phase_mass():
    from mpmath import mp as w
    w.dps=75
    R=w.mpf
    q=R('.65');n=R('.05568');d=R('.6');z=d*d;s=R('.8');r=s*s;g=R('2.4')
    a=1-d;b=1+d;f=g-d;t=g+d;W=f*t;h=1+g;X=(w.atanh(d)+w.atanh(d/g))/d;U=2*z*X
    P=(g+q)/W; J=h*P-1+n*r;D=1+r*(X-P-n);lam=q-1;beta=n*W;B=(2*h+lam)/(1-beta);K=2*h-r+beta*r+lam*B
    Y=z*J+r*(g*P-1+n*(g-z));print(w.nstr(Y/(2*(2-D)),24),w.nstr(J*d/D/21,24))
    def ex(k,x,tau):
      vv=1+x*R('.01692')
      y=x*R('.8362')
      c=(d*(1+y*y)+2*y)/(1+y*y+2*d*y)
      # choose l rational, giving r'=r vv^2/l
      ell=a*vv*(1-y)/(1+y)
      el2=b*vv*(1+y)/(1-y)
      pp=r*((1-tau*vv**k)/(1-tau))**(R(2)/k)
      u=(1-tau*ell)/(1-tau);v=(1-tau*el2)/(1-tau)
      p0=(1-2*tau)/2;p2=R(1)/2
      w0=p0/(1-tau);w2=p2/(1-tau)
      # w0*l0 + w2*l2 =u; w0/l0+w2/l2=v/pp.
      # v w0 l0^2 + (pp(w2^2-w0^2)-v u) l0+pp*w0*u=0
      mid=(u*v-pp*(w2-w0))/(2*v*w0)
      G=w.sqrt(mid**2-pp*u/v)
      plus=[mid-G,ell,(u-w0*(mid-G))/w2]
      minus=[pp/plus[2],el2,pp/plus[0]]
      p=[(1-2*tau)/2,tau,R(1)/2]
      def coord(mid,r1,r2,r3):
        t1=1-tau*mid
        t2=r-tau*mid*r2
        xx=(t2-r3*t1)/(r1-r3)
        return [xx/p[0],mid,(t1-xx)/p[2]]
      high=b+f*x
      low=h-W/(h-high)
      xp=coord(low,*minus[::-1])
      p=p[::-1]
      xm=coord(high,*plus[::-1])
      p=p[::-1]
      score=0
      def cost(f,k):return (f-k)*w.log(f/k)
      ss=[]
      for i in range(3):score+=cost(p[i]*plus[i],p[i]*minus[2-i])/2
      for ox,ot,u,rv in [(xp,xm,plus,minus),(xm,xp,minus,plus)]:
        if ox is xm:p=p[::-1]
        fl=0;v=0
        for i in range(2):
          fl+=p[i]*(rv[2-i]-u[i])
          dX=ox[i+1]-ox[i]
          F=(v+p[i]*(K-lam*(B-ox[i])-(B-ox[i])*u[i]+beta*u[i]*(B-ot[2-i])))/dX
          N=F-fl
          v=N*dX
          ss.extend([F,N])
          score+=cost(F,N)/2
      return (U-score,min(ss),max(ss),low,high,ell,el2)
    for x0 in ('1e-2','1e-3','3e-4','1e-4','3e-5','1e-5'):
     for tt in ['1e-3','1e-4','1e-5','1e-6','1e-8']:
      print(x0,tt,*[w.nstr(v,12) for v in ex(22,-R(x0),R(tt))[:3]])


def weights():
    import numpy as np
    from scipy.optimize import minimize
    g=2.4; z=.36; r=.64; d=.6; h=3.4; W=g*g-z
    X=(np.arctanh(d)+np.arctanh(d/g))/d
    def eval0(qn,kord):
     q,n=qn
     P=(g+q)/W;J=h*P-1+n*r;D=1+r*(X-P-n);k=g*g+z+2*g*z
     Y=z*h/W+(g+z)/W*q+r*g*n
     H=(np.array([q-n*k-z*J**2/D,q+n*k-Y**2/(2-D)])-z*J*J/D/(kord-1))
     l=1+(g+d)*(P+n*h)/(1-n*W)
     return [H,l,D,J,D+J*d*l+(q-1)*l*l/2]
    for m in [.64,.641526,.645,.65,.655,.66,.67,.68,.69,.7,.74,.77,.8]:
     x=minimize(lambda w:-min(eval0([m,w[0]],24)[0]),[.055],method="Nelder-Mead",options={"xatol":1e-13})
     print(m,x.x[0],eval0([m,round(x.x[0],5)],24))


def preliminary():
    import numpy as np
    from scipy.linalg import expm
    from count_tilt import I, Data, exact
    def float0(x):return (x.lo+x.hi)/(2*I.unit)
    c=Data(exact("2.4"))
    q,n,D,beta,J,Ss,L=map(float0,(c.q,c.n,c.D,c.beta,c.T,c.bound,c.bound))
    g=2.4;d=.6;h=3.4;s=.8;W=5.4;f=g-d;t=g+d;la=q-1
    U=2*d*(np.arctanh(d)+np.arctanh(d/g))
    B=(2*h+la)/(1-beta);K=2*h-.64+beta*.64+la*B;S=K/W
    M=np.array([[0,.4],[1.6,0]])
    T=np.array([[-h,3],[1.8,-h]])
    p=np.array([.5,.5])
    v=np.ones(2)
    Z=la*np.eye(2)-T-beta*M
    m=D+J*d*L+la*L**2/2;C=D-.36*J**2/(2*la)
    e=(J*d)**2*L+(J*d)*la*L**2+la**2*L**3/3
    G=e*(1/f+1/t)+(J*d/f)**2*2*d
    L0=G/(4*m);L1=L0*(B-(.4-t*L))
    R0=(B-1)/K;A=(K*((1+L)/f+(L-1)/t))
    print(U,q,J,D,S,K,R0,m,C,L0,L1,A)
    for T0 in (0,5,10,15,20,25,30,40,50,60,100):
     tail=p@expm(-Z*T0)@v
     integral=p@np.linalg.solve(Z,(np.eye(2)-expm(-Z*T0))@v)
     print(T0,tail,integral,U-K*S*(integral-R0)-A*tail)
    T0=50
    tail=p@expm(-Z*T0)@v
    inte=p@np.linalg.solve(Z,(np.eye(2)-expm(-Z*T0))@v)
    for t0 in (1e-6,1e-4,.001,.005,.01,.02,.05,.1,.2):
     P=np.linalg.solve(T,expm(T*t0)-np.eye(2))/t0
     for k in (2,4,6,8,10,16,32,64,128,256,512):
      j=p@(M/s)@np.linalg.matrix_power(P@M/s,k-1)@v
      A0=m+t0*(C+L1+K*L0*tail)
      A1=C+t0*(C+L1+K*L0*tail)
      C0=C*j*(1-1/k)**k
      a=(C0/max(min(A1,C0),A0))**(1/k)
      loss=(a-1)*(C if a>=1 else m)+a*t0*(C+L1+K*L0*tail)+C*j*(1-1/k)**(k-1)/k/a**(k-1)
      lb=(U-K*S*(inte-R0)-A*tail-2*loss)/(1+a*t0*C/2)
      if k in [2,4,6,8,16,64,256]:print(t0,k,'%.5g %.6g %.7f %.6g'%(j,a,lb, np.log10(j)+k*np.log10(s)+(k-1)*np.log10(t0)))


if __name__=="__main__":
    for experiment in [weights,equal_endpoints,phase_mass,preliminary]:
        print(experiment.__name__)
        experiment()
