"""Four matched pairs, three-dimensional future space. Numerical probes only."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from mesh_search import parameters, d, s2
from refine import vector

s = .8


def matrix(x, z, g, eigen):
    """x are the encoded logit/position variables, z gives the hidden action."""
    h = 1+g
    high, w, t = parameters(x)
    low = s2/high
    c = np.r_[high, low]
    p = np.r_[w*(1+t)/(2*high), w*(1-t)/(2*low)]
    incoming = np.roll(p*c, 2)
    y = p[:2]+eigen*s/high*p[2:]
    m = np.array([y[1], -y[0]])
    m = m/(np.sqrt(np.sum(m*m)/2))
    n = np.r_[m, eigen*s/high*m]
    b = n*np.r_[1,1,-1,-1]
    L = np.stack([np.ones_like(c), c, n, b],axis=1)
    delta, k, l, alpha, beta = z
    F = -l*b+alpha*n+beta*(c-1)
    F -= p@F+incoming@b
    R = np.stack([-c, 2*h-s2-2*h*c+delta*n, -k*n, F],axis=1)
    T = R@np.linalg.inv(L)
    return T, p, c, n


def evaluate(u, g, eigen):
    T,p,c,n = matrix(u[:4],u[4:],g,eigen)
    i,j = np.triu_indices(4,1)
    P = np.r_[p[i]*T[i,j], p[:2]*c[:2]]
    Q = np.r_[p[j]*T[j,i], p[2:]*c[2:]]
    F = np.r_[P,Q,p, u[:2]-.801, u[1]-u[0]]
    return P,Q,F


def obj(u,g,eigen):
    P,Q,F = evaluate(u,g,eigen)
    floor = 1.e-12
    L = np.where(P.real>floor,P,floor)
    R = np.where(Q.real>floor,Q,floor)
    return np.sum((L-R)*np.log(L/R)) + np.sum((P-L)**2+(Q-R)**2)*1.e4


def jac(u,g,eigen):
    return np.array([obj(u+1.e-20j*e,g,eigen).imag*1.e20 for e in np.eye(len(u))])


def guard(u,g,eigen):
    return evaluate(u,g,eigen)[-1]-1.e-9


def gjac(u,g,eigen):
    return np.stack([guard(u+1.e-20j*e,g,eigen).imag*1.e20 for e in np.eye(len(u))],axis=1)


def search(g, eigen, width, k0):
    h = g+1
    init = np.r_[1.6-width,1.6+width,-width*.7,0., 0.,h+k0,h+k0,0.,0.]
    base = 2*d*(np.arctanh(d)+np.arctanh(d/g))
    res = minimize(obj, init, args=(g,eigen), method='SLSQP', jac=jac,
                   constraints=[dict(type='ineq', fun=guard, jac=gjac, args=(g,eigen))],
                   options=dict(ftol=1.e-14,maxiter=450))
    u = res.x
    print(g,eigen, k0, width,res.nit,'%.13g'%(res.fun-base),np.min(guard(u,g,eigen)),u[:2],u[4],flush=True)
    return dict(g=g,eigen=eigen,width=width,k0=k0,message=res.message,nit=res.nit,
                initial=init.tolist(),candidate=u.tolist(),cost=float(res.fun),gap=float(res.fun-base),
                min_guard=float(np.min(guard(u,g,eigen))))


if __name__ == "__main__":
    out = []
    for g in [2.4, 2.385, 2.2, 1.5,1.,.8]:
        for e in (1,-1):
            for width,k0 in [(.03,2.),(.06,.2),(.1,10.)]:
                out.append(search(g,e,width,k0))
    Path(__file__).with_name('mode_search.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8',newline='\n')
