"""Direct gradient, safeguarded search and continuation in the number of pairs."""
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

from mesh_search import d, s2, parameters, cost, seed


def vector(x, t, w):
    return np.r_[x, t[:-1]-t[-1], np.log(w[:-1]/w[-1])]


def gradient(z, g):
    """Reverse differentiation in O(n); complex input is used for testing the Hessian."""
    x, w, t = parameters(z)
    y = s2/x
    a, b = w*(1+t)/2, w*(1-t)/2
    h, c = 1+g, 2+2*g-s2
    def tail(q):
        return np.cumsum(q[::-1])[::-1]
    j = tail(w*t)
    u = tail(-b*x+2*h*a-c*a/x)
    v = tail(a*y-2*h*b+c*b/y)
    l = np.r_[y[0], x[:-1]]
    p = u-l*j
    q = u-x*j
    r = v[1:]-y[1:]*j[1:]
    s = v[1:]-y[:-1]*j[1:]
    if (min(p.real)<=0 or min(q.real)<=0 or np.any(r.real<=0) or np.any(s.real<=0)
            or np.any(np.abs(t.real)>=1) or x[0].real<=.8 or np.any(np.diff(x).real <= 0)):
        return np.inf, np.zeros_like(z)
    a1 = np.log1p(j*(x-l)/q)
    a2 = np.log1p(j[1:]*(y[:-1]-y[1:])/s)
    value = np.sum(2*w*t*np.arctanh(t))+np.sum(j*a1)+np.sum(j[1:]*a2)
    dj = a1+j*(x/q-l/p)
    dj[1:] += a2+j[1:]*(y[:-1]/s-y[1:]/r)
    dj = np.cumsum(dj)
    du = np.cumsum(j*(1/p-1/q))
    dv = np.cumsum(np.r_[0., j[1:]*(1/r-1/s)])
    dx = j*j/q+du*(-b+c*a/x**2)
    dx[:-1] -= j[1:]**2/p[1:]
    dy = a*dv-c*b*dv/y**2
    dy[0] -= j[0]**2/p[0]
    dy[1:] -= j[1:]**2/r
    dy[:-1] += j[1:]**2/s
    da = du*(2*h-c/x)+dv*y
    db = -du*x+dv*(-2*h+c/y)
    dt = w*(dj+2*(np.arctanh(t)+t/(1-t*t))+(da-db)/2)
    dw = t*(dj+2*np.arctanh(t))+((1+t)*da+(1-t)*db)/2
    k = np.sum(dt)/np.sum((x-y)*w)
    dt -= k*w*(x-y)
    dw += k*(x+y-2*s2-(x-y)*t)
    dx += k*w*(1-t)
    dy += k*w*(1+t)
    dx -= dy*y/x
    dl = w*(dw-np.sum(w*dw))
    return value, np.r_[dx,dt[:-1],dl[:-1]]


def test():
    for g in [2.2, 1.5, 1., .8, .65]:
        for n in (2, 4, 11):
            u = seed(n, .02)
            u[n:] += np.sin(np.arange(2*n-2))*.008
            v, r = gradient(u, g)
            assert np.isfinite(v) and abs(v-cost(u,g))<2e-13
            err = max(abs(r[i]-cost(u+1.e-25j*e,g).imag*1.e25) for i, e in enumerate(np.eye(len(u))))
            assert err<2e-12, err
    print("15 complex-step gradient checks OK", flush=True)


def fit(z, g, maxiter=250):
    # Newton when the Hessian permits, a damped direction otherwise.
    val, r = gradient(z, g)
    assert np.isfinite(val)
    history = []
    code = "limit"
    for step in range(maxiter):
        hess = np.stack([gradient(z+1.e-20j*e,g)[1].imag*1.e20 for e in np.eye(len(z))])
        assert np.max(abs(hess-hess.T)) < 1.e-6*max(1., np.max(abs(hess)))
        s = np.maximum(1.e-7, np.sqrt(abs(np.diag(hess))))
        H = (hess+hess.T)/2/s[:,None]/s[None,:]
        lam = np.linalg.eigvalsh(H)[0]
        tau = max(0, -1.25*lam, 1e-5-lam if lam<0 else 0)
        dv = -np.linalg.solve(H+tau*np.eye(len(z)), r/s)/s
        if (np.max(abs(r))<2e-12 and np.max(abs(dv))<2e-6) or abs(np.dot(dv,r))<1.e-19:
            code = "small predicted decrease"
            break
        alpha = min(1., .7/max(1e-12,np.max(abs(dv))))
        x = z[:(len(z)+2)//3]
        diff = np.diff(dv[:len(x)])
        if np.any(diff<0):
            alpha = min(alpha,.7*np.min(np.diff(x)[diff<0]/-diff[diff<0]))
        for back in range(26):
            y = z+alpha*dv
            v, new = gradient(y, g)
            if v <= val+.001*alpha*np.dot(r,dv)+1e-15:
                break
            alpha *= .5
        if back==25 or alpha<1e-12:
            code = "lost step"
            break
        z, val, r = y, v, new
        history.append((float(val),float(alpha)))
    return z, dict(nit=len(history), claim=float(val), max_gradient=float(np.max(abs(r))),
                   candidate=z.tolist(), stop=code)


def grow(z):
    x, w, t = parameters(z)
    vertical = np.interp(np.linspace(0,1,len(t)+1),np.linspace(0,1,len(t)),t)
    def interp(v):
        p = np.linspace(0,1,len(v))
        res = np.interp(np.linspace(0,1,len(v)+1), p, v)
        return res
    return vector(interp(x), vertical, interp(w))


def run():
    test()
    out = []
    for g, span in [(2.2, .03), (1.5,.17),(1.,.21),(.8,.14),(.65,.05)]:
        z = seed(2, span)
        for n in range(2, 13):
            if n>2:
                z = grow(z)
            try:
                z, rec = fit(z,g,70)
            except AssertionError:
                print(g,n,"infeasible start",flush=True)
                out.append(dict(g=g,n=n,stop="infeasible start",initial=z.tolist()))
                break
            rec.update(g=g,n=n)
            print(g,n,rec["nit"],rec["claim"],rec["stop"],rec["max_gradient"],flush=True)
            out.append(rec)
    data = dict(numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0], cases=out)
    Path(__file__).with_name('refine.json').write_text(json.dumps(data, indent=2)+'\n',encoding='utf8',newline='\n')


if __name__ == "__main__":
    run()
