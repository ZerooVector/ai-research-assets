"""Floating search over Jacobi generators. No bound is certified by this program."""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import minimize

a = 19/21
gap = 2*(1-a*a)**.5
L, M = 2-gap/2, 2+gap/2
s = a/(1+gap/2)
Z = 1-s*s
rate = .35/Z
logfloor = 1.e-6


def jacobi(p, x, tail=False):
    c = -gap*np.cumsum(p*x)[:-1]/np.diff(x)
    d = (np.r_[c,0]+np.r_[0,c])/p
    e = -c/np.sqrt(p[1:]*p[:-1])
    lam, f = eigh_tridiagonal(d, e, lapack_driver='stev')
    if tail:
        # Original (rejected) orientation for the negative control.
        f *= np.sign(f[0])
        f[:,1] *= -1
        return c, d, e, L+lam, f
    # A Jacobi eigenvector has exactly k changes of sign. Use the
    # recurrence sign at its largest component, away from the tiny tails.
    idx = np.argmax(np.abs(f),axis=0)
    n = len(p)
    side = np.ones(n)
    a0,a1 = np.zeros(n),np.ones(n)
    for i in range(n-1):
        a0,a1 = a1, ((lam-d[i])*a1-(e[i-1]*a0 if i else 0.))/e[i]
        side[idx==i+1] = np.sign(a1[idx==i+1])
        div = np.maximum(np.abs(a0),np.abs(a1))
        a0,a1 = a0/div,a1/div
    f *= side*np.sign(f[idx,np.arange(n)])
    f[:,1] *= -1
    return c, d, e, L+lam, f


def pack(p, x, eta=0., w=None):
    n = len(p)
    h = np.diff(x)
    if w is None:
        w = np.zeros(n-2)
    return np.r_[np.log(p[:-1]/p[-1]),np.log(h[:-1]/h[-1]),eta,w]


def unpack(z, n):
    p = np.exp(np.r_[z[:n-1],0])
    p /= p.sum()
    h = np.exp(np.r_[z[n-1:2*n-3],0])
    v = np.r_[0,np.cumsum(h)]
    v -= p@v
    sd = np.sqrt(p@(v*v))
    return p,v/sd,z[2*n-3],z[2*n-2:]


def entropy(U, V, b, c):
    # Logarithm and a quadratic exterior penalty are used only for search.
    X, Y = np.maximum(U,logfloor), np.maximum(V,logfloor)
    dX, dY = (U-X)/logfloor,(V-Y)/logfloor
    J = np.log(Y/X)
    D = b*Y-c*X
    E = D@J + ((dX-1)@dX+(dY-1)@dY)*logfloor
    gU = np.where(U>logfloor,-c*J-D/X,2*dX-1)
    gV = np.where(V>logfloor,b*J+D/Y,2*dY-1)
    return E, gU,gV,Y*J,-X*J


def obj(z, mask, get=False, chart=False):
    n = len(mask)+2
    p,x,eta,w = unpack(z,n)
    cond, diag, off, lam, f = jacobi(p,x)
    lam[:2] = L,M
    if chart:
        q = n-1-int(mask.sum())
        T = np.r_[f[:q,2:]*(1-mask),f[q:,2:]*mask]
        R = np.column_stack([np.r_[M*s*f[:q,1],np.zeros(n-q)],
                             np.r_[np.zeros(q),-M*s*f[q:,1]],T])
        y = np.exp(np.r_[eta,w,0])
        d0,d1 = np.linalg.solve(R,np.column_stack([-L*f[:,0],y*f[:,0]])).T
        b0 = -(d0[0]*d1[1]+d0[1]*d1[0])
        c0 = d0[0]*d0[1]-1
        scale = 2*c0/(b0+np.sqrt(b0*b0-4*d1[0]*d1[1]*c0))
        theta = d0 + scale*d1
        eta,w = np.log(theta[1]),theta[2:]
    u = np.r_[L,-M*s*np.exp(eta),w*mask]
    v = np.r_[L,M*s*np.exp(-eta),w*(1-mask)]
    B, C = u/lam, v/lam
    U,V,b,c = f@u,f@v,f@B,f@C
    E,gU,gV,gb,gc = entropy(U,V,b,c)
    if get:
        return dict(n=n,p=p,x=x,lam=lam,f=f,b=b,c=c,U=U,V=V,mu=b*c/Z,
                    alpha=b*V/Z,delta=c*U/Z,t=U/b,r=V/c,
                    E=rate*E,eta=eta,w=w,mask=mask)
    gu, gv = f.T@gU+(f.T@gb)/lam, f.T@gV+(f.T@gc)/lam
    gw = (gu* np.r_[0,0,mask]+gv*np.r_[0,0,1-mask])[2:]
    geta = gu[1]*u[1]-gv[1]*v[1]
    dlam = -(B*(f.T@gb)+C*(f.T@gc))/lam
    dlam[:2] = 0
    gf = np.outer(gU,u)+np.outer(gV,v)+np.outer(gb,B)+np.outer(gc,C)
    if chart:
        gt = np.r_[M*s*gv[1],-M*s*gu[1],gw]
        gh = np.r_[theta[1],theta[0],np.zeros(n-2)]
        lm = np.linalg.solve(R.T,gt-gh*((gt@d1)/(gh@d1)))
        gf[:q] -= np.outer(lm[:q],v)
        gf[q:] -= np.outer(lm[q:],u)
        gf[:,0] += lm*y*scale
        geta,gw = (lm*y*scale*f[:,0])[0], (lm*y*scale*f[:,0])[1:-1]
    T = (f.T@gf)/(lam[None,:]-lam[:,None]+np.eye(n))
    np.fill_diagonal(T,dlam)
    H = f@((T+T.T)/2)@f.T
    aa,bb = H.diagonal(),H.diagonal(1)
    gcond = aa[:-1]/p[:-1]+aa[1:]/p[1:]-2*bb/np.sqrt(p[1:]*p[:-1])
    gp = -(aa*diag+np.r_[bb*off,0]+np.r_[0,bb*off])/p
    dx = np.diff(x)
    q = gcond*cond/dx
    R = np.r_[(-gap*gcond/dx)[::-1].cumsum()[::-1],0]
    gp += x*R
    gx = p*R+np.r_[q,0]-np.r_[0,q]
    gp -= x*gx.sum()+.5*x*x*(x@gx)
    gx -= p*(gx.sum()+x*(x@gx))
    gh = dx*gx[::-1].cumsum()[::-1][1:]
    return rate*E,rate*np.r_[(p*(gp-p@gp))[:-1],gh[:-1],geta,gw]


def initial(n, frac=.008):
    x = np.linspace(-1,1,n)
    p = np.r_[(1-frac)/2,np.full(n-2,frac/(n-2)),(1-frac)/2]
    return pack(p,x)


def run(z,mask,nit=500):
    n = len(mask)+2
    return minimize(obj,z,args=(mask,),method='L-BFGS-B',jac=True,
                    options=dict(maxiter=nit,ftol=2e-14,gtol=1e-10,maxls=50,maxcor=35),
                    bounds=[(-9.,6.)]*(n-1)+[(-6.,5.)]*(n-2)+[(-2.,2.)]+[(-4.,4.)]*(n-2))


def bits(n,k):
    return np.array([(k>>i)&1 for i in range(n-2)])


def test():
    rng = np.random.default_rng(119)
    for n in (4,5,9):
        z = initial(n)+rng.normal(0,.0002,3*n-4)
        mask = bits(n,21)
        e,g = obj(z,mask)
        unit = np.eye(len(z))*1.e-6
        gg = np.array([(obj(z+d,mask)[0]-obj(z-d,mask)[0])/2e-6 for d in unit])
        print(n,e,np.max(np.abs(g-gg)),obj(z,mask,True)['U'].min())
        assert np.max(np.abs(g-gg))<1e-5


if __name__ == '__main__':
    test()
    for n in range(3,8):
        for k in range(1<<(n-3)):
            mask = bits(n,k)
            res = run(initial(n),mask)
            vals = obj(res.x,mask,True)
            print(n,k,res.fun,res.nit,min(vals['U'].min(),vals['V'].min()),
                  abs(res.jac).max(),flush=True)
