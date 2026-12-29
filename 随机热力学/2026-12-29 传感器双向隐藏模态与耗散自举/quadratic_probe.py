"""Reduced second variation for split reference models. Search only."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution


def coeff(d,g,k,e):
    x,y,u,v = 1+d*e,1-d*e,g-d*e,g+d*e
    a = np.arctanh(d)+np.arctanh(d/g)
    z,w = 1-d*d,g*g-d*d
    # Variables F=f/x, J=j/y, n, m
    f,j,n,m = np.diag([x,y,1.,1.])
    xi = ((u-k)*f-n)/(2*d*e)
    zeta = (m-(v-k)*j)/(2*d*e)
    def op(u,v):
        return (np.outer(u,v)+np.outer(v,u))/2
    def sq(u):
        return np.outer(u,u)
    return (.5*sq(f/x-j/y)+g*sq(xi/u-zeta/v)+sq(f-j+xi-zeta)/k
            +(a/d+1/z+k/w)*op(f,j)+(op(f,m)+op(j,n))/w)


def pencil(d,g,ang,k,l,return_basis=False,legacy=False):
    # Under plus the 2-d contrast space has null directions n and m at right angles.
    # Under minus the two directions are multiplied by s/x and s/y respectively.
    s = np.sqrt(1-d*d)
    n = np.array([np.cos(ang),np.sin(ang)])
    m = np.array([-n[1],n[0]])
    H = np.zeros((8,8))
    E = np.eye(8)
    for i,e in enumerate([-1,1]):
        for side,speed in enumerate([k,l]):
            sign = (-1)**side
            A = np.array([sign*E[i],sign*E[i+2],n[i]*(s/(1+d*e))**side*E[4+side],
                         m[i]*(s/(1-d*e))**side*E[6+side]])
            H += A.T@coeff(d,g,speed,e*sign)@A
    if return_basis:
        return H
    Q = H[:4,:4]-H[:4,4:]@np.linalg.solve(H[4:,4:],H[4:,:4])
    # The old scaling broke down when a diagonal was negative.
    t = np.sqrt(np.diag(Q).clip(1.e-9) if legacy else np.maximum(1.,np.abs(np.diag(Q))))
    return np.linalg.eigvalsh(Q/t[:,None]/t[None,:])[0]


def scan(d,g,legacy=False):
    def target(v):
        return pencil(d,g,v[0],np.exp(v[1]),np.exp(v[2]),legacy=legacy)
    r = differential_evolution(target,[(0,np.pi/2),(-5,9),(-5,9)],seed=6230,
                               maxiter=120,tol=1e-8)
    return dict(d=d,g=g,normalization="discarded_clip" if legacy else "abs_floor_one",
                objective=r.fun,angle=r.x[0],speeds=np.exp(r.x[1:]).tolist(),
                evaluations=int(r.nfev),message=str(r.message))


if __name__=="__main__":
    rows = []
    for legacy in [False,True]:
        for g in [1.5,2.2,2.385,2.4]:
            rows.append(scan(.6,g,legacy))
            print(rows[-1],flush=True)
    Path(__file__).with_name("quadratic_probe.json").write_text(
        json.dumps(rows,indent=2)+"\n",encoding="utf8",newline="\n")
