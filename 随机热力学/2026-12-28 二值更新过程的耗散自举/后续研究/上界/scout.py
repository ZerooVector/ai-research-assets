"""Optional exploratory diagnostics only. Not used by the certificate.
NumPy 2.5.5 and SciPy 1.18.1, OPENBLAS_NUM_THREADS=1.
Each section starts again from the public seed. Values in micro-units above 2.727407.
"""
from chain import read
import numpy as np
z,m,p = (np.array(f,dtype=float) for f in read('public_witness.json',90))
r=p/m
a=19/21
def cost(x,v,w):
    d=v*(1-a*x)
    c=np.cumsum(w-d)[:-1]
    h=np.diff(x)
    t=v*(-2*x-a*(1+x*x))
    L=np.cumsum(t[:-1]-np.r_[0,c[:-1]*h[:-1]])/h
    R=L-c
    if np.min([L,R])<=0 or np.min(h)<=0:return float("nan")
    return 7/20*(np.sum((w-d)*np.log(w/d))+np.sum(c*np.log1p(c/R)))
f1=np.gradient(r[:-1],z[:-1])
g=np.gradient(z[:-1])
def child(n=4,t=1,o=1,d=1,c=1):
    u=t*(np.arange(n)+.5-n/2)/n
    l=g.copy()
    l[0]*=o
    l[-1]*=d
    e=l[:,None]*u
    x=np.r_[(z[:-1,None]+e).flatten(),z[-1]]
    v=np.r_[np.repeat(m[:-1]/n,n), m[-1]]
    w=np.r_[(r[:-1,None]+c*f1[:,None]*e).flatten(),r[-1]]*v
    w[:-1]*=(z[-1]-a)/np.dot(z[-1]-x[:-1],w[:-1])
    w[-1]=1-w[:-1].sum()
    return (cost(x,v,w)-2.727407)*1e6

def early(n,mode1=1,mode2=1,mode3=1,width=1.0):
    zz=z[:-1]; mm=m[:-1]; rr=r[:-1]
    t=(np.arange(n)+.5)/n-.5
    def approx(y,b):
        yp=np.gradient(y,edge_order=2)
        ypp=np.gradient(yp,edge_order=2)
        return (y[:,None]+(yp[:,None]*t+(ypp[:,None]/2)*(t*t))*b).flatten()
    x=np.r_[approx(zz,mode1),z[-1]]
    v=np.r_[approx(mm,mode2)/n,m[-1]]
    w=np.r_[approx(rr,mode3),r[-1]]*v
    for vv,tt in ((v,0),(w,a)):
        vv[:-1]*=(z[-1]-tt)/np.dot(z[-1]-x[:-1],vv[:-1])
        vv[-1]=1-vv[:-1].sum()
    return (cost(x,v,w)-2.727407)*1e6

def sub(n, xl=1, xr=1, k=.5, b=1, mode2=0, mode3=1, rmode=0):
 zz=z[:-1]; mm=m[:-1]; rr=r[:-1]
 t=(np.arange(n)+.5)/n-.5
 def approx(y,kk,b,cc=1):
    h=np.diff(y)
    yp=np.r_[h[0]+cc*(h[0]-h[1]),h,h[-1]+cc*(h[-1]-h[-2])]
    if y is zz:
        yp[0]*=xl
        yp[-1]*=xr
    return (y[:,None]+((yp[1:]+yp[:-1])[:,None]*t/2+np.diff(yp)[:,None]*(t*t)*kk)*b).flatten()
 x=np.r_[approx(zz,k,b),z[-1]]
 v=np.r_[approx(mm,.5,mode2)/n,m[-1]]
 w=np.r_[approx(rr,.5,mode3),r[-1]]*v
 for vv,tt in ((v,0),(w,a)):
    vv[:-1]*=(z[-1]-tt)/np.dot(z[-1]-x[:-1],vv[:-1])
    vv[-1]=1-vv[:-1].sum()
 return (cost(x,v,w)-2.727407)*1e6

def grad(x,v,w):
 d=1-a*x
 delta=v*d
 c=np.cumsum(w-delta)[:-1]
 h=np.diff(x)
 g=-2*x-a*(1+x*x)
 W=np.cumsum((v*g)[:-1]-np.r_[0,c[:-1]*h[:-1]])
 L=W/h
 R=L-c
 if np.min([L,R])<=0 or np.min(h)<=0:raise ValueError('nonpositive')
 log=np.log1p(c/R)
 b=np.log(w/delta)
 obj=np.sum((w-delta)*b)+np.sum(c*log)
 def accum(x):return np.r_[np.cumsum(x[::-1])[::-1],0.]
 dW=accum(-c*c/(L*R*h))
 dJ=accum(log+c/R-h*dW[1:])
 dv=g*dW+d*(-dJ-b+1-w/delta)
 dw=dJ+b+1-delta/w
 return obj,dv,dw
def fit(n,xx=None,xxmode=1):
 if xx is None:
    zz,mm,rr=z[:-1],m[:-1],r[:-1]
    t=(np.arange(n)+.5)/n-.5
    def interp(y):
        h=np.diff(y)
        yp=np.r_[h[0]+(h[0]-h[1]),h,h[-1]+(h[-1]-h[-2])]
        return (y[:,None]+(yp[1:]+yp[:-1])[:,None]*t/2+np.diff(yp)[:,None]*(t*t)).flatten()
    x=np.r_[interp(zz),z[-1]]
    v=np.repeat(mm,n)/n
    w=interp(rr)*v
 else:x,v,w=xx
 D=x[-1]-x[:-1]
 def norm(v,b):
    u=v*((x[-1]-b)/np.dot(v,D))
    return np.r_[u,1-u.sum()]
 def der(u,y,b):
    g=y[:-1]-y[-1]
    return u[:-1]*(g-D*np.dot(u[:-1],g)/(x[-1]-b))
 def fn(theta,ret=False):
    p,q=np.split(theta,2)
    V=norm(v*np.exp(p),0)
    W=norm(w*np.exp(p+q),a)
    if ret:return x,V,W
    obj,dv,dw=grad(x,V,W)
    da,db=der(V,dv,0),der(W,dw,a)
    return (obj*0.35-2.727407)*1e6,np.r_[da+db,db]*.35e6
 return fn
from scipy.optimize import minimize
def bary(levels=6,factor=.49):
    x,v,w=z,m,p
    for i in range(levels):
        mids=(x[:-2]+x[1:-1])/2
        X=np.r_[x,mids]
        order=np.argsort(X)
        def split(u):
            t=u.copy()
            add=(u[:-2]+u[1:-1])*factor/2
            t[:-2]-=add/2
            t[1:-1]-=add/2
            return np.r_[t,add][order]
        x,v,w=X[order],split(v),split(w)
        print("bary",len(x),float((cost(x,v,w)-2.727407)*1e6))

if __name__=="__main__":
    bary()
    for n in (4,8,16,32,64,128):
        print("screen",n,"twins",child(n),"curvature",early(n,mode2=0),
              "plain",sub(n),"selected",sub(n,xl=1.6,k=1.5))
    for n in (16,64,128):
        for k in (1,1.25,1.5):
            for xl in (1.4,1.45,1.5,1.55,1.6,1.65,1.7,1.75,1.8):
                print("scan",n,k,xl,float(sub(n,xl=xl,k=k)))
    for n in (1,2,4,8,16):
        fn=fit(n)
        t=np.zeros(178*n)
        for steps in (1,10,100,500):
            res=minimize(fn,t,method='L-BFGS-B',jac=True,
                         options=dict(maxiter=steps,maxcor=15,ftol=1e-12,gtol=1e-9),
                         bounds=[(-.2,.2)]*len(t))
            print("fixed",n,steps,res.nit,float(res.fun),np.max(np.abs(res.jac)),res.message)
            t=res.x
