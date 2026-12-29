"""Numerical search for symmetric paired chains. Verify candidates with mesh_check.py."""
import json
import sys
from pathlib import Path
import numpy as np
import scipy
from scipy.optimize import minimize

d = 0.6
s2 = 0.64


def parameters(z):
    n = (len(z)+2)//3
    x = z[:n]
    t = d+np.r_[z[n:2*n-1], 0.]
    w = np.exp(np.r_[z[2*n-1:], 0.])
    w /= np.sum(w)
    y = s2/x
    t = t+np.sum((x+y-2*s2-(x-y)*t)*w)/np.sum((x-y)*w)
    return x, w, t


def cost(z, g):
    x, w, t = parameters(z)
    y = s2/x
    a, b = w*(1+t)/2, w*(1-t)/2
    h = 1+g
    def tail(arr):
        return np.cumsum(arr[::-1])[::-1]
    J = tail(w*t)
    H = tail(-b*x+2*h*a-(2*h-s2)*a/x)
    L = tail(a*y-2*h*b+(2*h-s2)*b/y)
    left = np.r_[y[0], x[:-1]]
    denH = H-x*J
    denL = L[1:]-y[:-1]*J[1:]
    if (np.min(denH.real) <= 0 or np.any(denL.real <= 0)
            or np.any(np.abs(t.real) >= 1) or x[0].real <= .8 or np.any(np.diff(x).real < 0)):
        return 1000+0j
    return (np.sum(2*w*t*np.arctanh(t))+np.sum(J*np.log1p(J*(x-left)/denH))
            + np.sum(J[1:]*np.log1p(J[1:]*(y[:-1]-y[1:])/denL)))


def objective(z, g):
    z = z.astype(complex)
    f = cost(z, g)
    jac = np.empty(len(z))
    for i in range(len(z)):
        z[i] += 1j*1e-20
        jac[i] = cost(z, g).imag/1e-20
        z[i] = z[i].real
    return f.real*1e4, jac*1e4


def seed(n, spread):
    x = 1+d+spread*np.linspace(-1, 1, n)
    return np.r_[x, np.zeros(2*n-2)]


def solve(n, spread, g):
    init = seed(n, spread)
    res = minimize(objective, init, args=(g,), method="BFGS", jac=True,
                   options={"gtol": 1e-9, "maxiter": 900})
    x, w, t = parameters(res.x)
    c = res.fun/1e4
    print(n, res.message, res.nit, c, 2*d*(np.arctanh(d)+np.arctanh(d/g))-c,
          x[0], x[-1], w[0], w[-1], flush=True)
    return dict(n=n, spread=spread, g=g, initial=list(map(float, init)), candidate=list(map(float, res.x)),
                nit=res.nit, claim=c, message=str(res.message), max_gradient=float(max(abs(res.jac))/1e4))


if __name__ == "__main__":
    cases = []
    for g, width in [(2.2, .03), (1.5, .18), (1., .18), (.8, .135), (2.4, .012)]:
        for n in [2, 3, 4, 6, 8]:
            cases.append(solve(n, width, g))
    data = dict(numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0], cases=cases)
    Path(__file__).with_name("mesh_search.json").write_text(json.dumps(data, indent=2)+"\n", encoding='utf8', newline='\n')
