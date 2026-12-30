"""Numerical localization of dual slack on a proposed path. No lower bound."""
import numpy as np
from pathlib import Path
import json
from path_search import *
from enlarge import seed


def points(data,x):
    grid = np.array(data['x'])
    i = np.clip(np.searchsorted(grid,x)-1,0,len(grid)-2)
    left,right,pl,pr = [np.array(data[name]) for name in ('al','ar','pl','pr')]
    steps = np.diff(grid)
    A0 = data['A0']
    AA = A0+np.r_[0,(steps*(left+right)/2).cumsum()]
    BB = data['B0']+np.r_[0,(steps*(AA[:-1]+steps*(2*left+right)/6-pl-pr)).cumsum()]
    AA = AA[:-1]
    BB = BB[:-1]
    H = np.interp(x,grid,data['H'])
    t = x-grid[i]
    l = left[i]
    c = (right[i]-l)/steps[i]
    A = AA[i]+t*(l+c*t/2)
    B = BB[i]+t*(AA[i]-2*pl[i]+t*(l/2-(pr[i]-pl[i])/steps[i]+t*c/6))
    u,w,g,m,k,D = [data['values'][v] for v in 'uwcmkD']
    lam = data['lam']
    d = (3+lam)/a
    K = A*(lam*x-d-a)+m*x+k+L*H
    U = B+u+w*x-H/2
    V = A*(x+d)-B+g-H/2
    bound = -(k+u+a*w+g+(1-a*a)*D)
    return A,B,H,K,U,V,D,bound


def path(rec,lam):
    z,m = seed(len(rec['mass']),rec)
    d = obj(z,m,True,True)
    p,b,c,mu,x,f,l,t,r = [d[k] for k in ('p','b','c','mu','x','f','lam','t','r')]
    u = np.log(c/b)/2
    P = -gap*np.cumsum(p*x)[:-1]/np.diff(x)*c[:-1]*b[1:]/np.sqrt(p[1:]*p[:-1])/Z
    N = P*np.exp(2*np.diff(u))
    d = (3+lam)/a
    C = (1+lam)*d+a
    x,y = [C*(f@((f.T@q)/(lam+l)))/q-d for q in (b,c)]
    return mu,p,u,P,N,x,y,r,t


def calc(rec,data,reverse=False):
    mu,p,u,P,N,x,y,r,t = path(rec,data['lam'])
    if reverse:
        t,r = r,t
        x,y = y,x
        P,N = N,P
    A,B,H,K,U,V,D,bound = points(data,x)
    cut = mu*((r-t)*np.log(r/t)+K+U*r+V*t+D*r*t)
    J = (P-N)*np.log(P/N)
    E = (P+N)/2*(H[1:]+H[:-1])-2*np.sqrt(P*N*H[1:]*H[:-1])
    Hgap = np.sqrt(P*N)*(np.sqrt(H[1:])*(p[:-1]*mu[1:]/(p[1:]*mu[:-1]))**.25-
                           np.sqrt(H[:-1])*(p[1:]*mu[:-1]/(p[:-1]*mu[1:]))**.25)**2
    R = np.diff(x)*(P*A[:-1]-N*A[1:])-(P-N)*np.diff(B)
    rem = J-E-R
    tot = np.sum(J)+mu@((r-t)*np.log(r/t))
    scale = .35
    check = sum(cut)+sum(Hgap)+sum(rem)
    print('V %.12f estimated %.12f delta %.4g, check %.3g'%(tot*scale,bound*scale,
                       (tot-bound)*scale,(tot-bound-check)*scale))
    for name,v in [('cut',cut),('E',Hgap),('internal',rem)]:
        k = len(mu)//2-1
        print(name,'sum %.5g middle %.5g l %.5g r %.5g tail %.5g max %d %.5g'%
              (scale*sum(v),scale*v[k],scale*sum(v[:k]),scale*sum(v[k+1:]),
               scale*(sum(v[:len(mu)//10])+sum(v[-len(mu)//10:])),
               np.argmax(v),scale*max(v)))
    return cut,Hgap,rem


if __name__ == "__main__":
    for n in map(int,sys.argv[1:]):
        rec = json.loads(Path('more/%d.json'%n).read_bytes())
        data = json.loads(Path('test750.json').read_bytes())
        for reverse in (False,True):
            print(n,reverse)
            calc(rec,data,reverse)
