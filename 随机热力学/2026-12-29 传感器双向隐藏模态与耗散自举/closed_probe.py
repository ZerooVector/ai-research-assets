"""Construct the piecewise optimal hidden-field tangent and test its residual numerically."""
import numpy as np
import json
from pathlib import Path
from mesh_search import parameters, s2
ROOT = Path(__file__).resolve().parent


def get(rec):
    g = rec['g']
    h = 1+g
    c = 2*h-s2
    x,w,t = parameters(np.array(rec['candidate']))
    y = s2/x
    a,b = w*(1+t)/2,w*(1-t)/2
    u = np.r_[y[::-1],x]
    j = np.r_[-(w*t)[::-1],w*t]
    z = np.r_[(2*h*b-c*b/y-a*y)[::-1],2*h*a-c*a/x-b*x]
    def tail(s):
        return np.cumsum(s[::-1])[::-1][1:]
    K = tail(z)/tail(j)
    return u,K,x,w,t


def primitives(u,K):
    q = 1/(K-u[:-1])
    r = 1/(K-u[1:])
    hh = np.diff(u)
    W = np.r_[0.,np.cumsum(r-q)]
    D = W[:-1]-q
    L = np.r_[0.,np.cumsum(np.log1p(hh*r)-D*hh)]
    def calc(x):
        i = np.searchsorted(u,x,side='right')-1
        a = np.clip(i,0,len(K)-1)
        l = np.where(i<0,0,i)
        z = x-u[l]
        ext = (i<0)|(i>=len(K))
        m = np.where(i<0,q[0],r[-1])
        t = np.where(ext,0,z)
        b = np.where(ext,m*m*z,1/(K[a]-x)-q[a])
        w = W[l]+b
        y = L[l]+np.where(ext,z*(2*m-W[l])-m*m*z*z/2,np.log1p(t/(K[a]-u[l]-t))-D[a]*t)
        return w,y
    return calc


def residual(rec):
    g = rec['g']
    h = 1+g
    u,k,x,w,t = get(rec)
    field = primitives(u,k)
    def basis(x):
        y = s2/x
        W,L = field(x)
        Z,M = field(y)
        A = ((x-h)**2-g*g+.36)/x*W+L-M
        B = ((y-h)**2-g*g+.36)/y*Z+M-L
        return A,B
    A,B = basis(x)
    # The derivative w.r.t. flux a,b at fixed x has to equal a linear combination of mass and mean constraints.
    da = A+2*np.arctanh(t)+2*t/(1+t)
    db = B-2*np.arctanh(t)-2*t/(1-t)
    mat = np.c_[np.ones(2*len(x)),1/np.r_[x,s2/x]]
    mu,nu = np.linalg.lstsq(mat,np.r_[da,db],rcond=None)[0]
    def val(y):
        P,Q = basis(y)
        P = P-mu-nu/y
        Q = Q-mu-nu*y/s2
        b = (Q-P)/2
        z = np.arcsinh(b)/2
        for _ in range(7):
            z -= (2*z+np.sinh(2*z)-b)/(2+2*np.cosh(2*z))
        return (P+Q)/2-2*np.sinh(z)**2
    R = h+np.sqrt(g*g-.36)
    pts = np.r_[np.linspace(.8,R,20000),x,(x[:-1]+x[1:])/2]
    loss = val(pts)
    i = np.argmin(loss)
    print(g,len(x),'gap',rec['claim']-mu-nu-min(loss), 'where',pts[i],'cost',mu+nu,'min',min(loss),'range',x[0],x[-1],
          'contact',max(abs(val(x))), 'K',k[0],k[len(x)-1],k[-1],flush=True)
    return mu,nu


if __name__ == '__main__':
    for r in json.loads((ROOT/"deep.json").read_bytes())["cases"]:
        if r['n'] in (16,64,128):
            residual(r)
