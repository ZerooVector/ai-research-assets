"""Matched four pairs, without equating the two signs. Search only."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

D = 0.6
S = 0.8
BASIS = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
II,JJ = np.triu_indices(4,1)


def masses(rate, frac):
    h = frac[...,0,None]
    t = frac[...,1,None]
    u = h*rate[...,0,None]+(1-h)*rate[...,1,None]
    v = t*rate[...,2,None]+(1-t)*rate[...,3,None]
    w = (v-1)/(v-u)
    return np.concatenate([w*h,w*(1-h),(1-w)*t,(1-w)*(1-t)],axis=-1)


def block(rate, mass, incoming, n, g, pars):
    h = 1+g
    delta,k,l,alpha,beta = np.moveaxis(pars,-1,0)[...,None]
    extra = ((n[...,2,None]-n[...,3,None])*BASIS[:,0]
            -(n[...,0,None]-n[...,1,None])*BASIS[:,1])/2
    one = np.ones_like(n)
    V = np.stack([one,rate,n,extra],axis=-1)
    last = -l*extra+alpha*n+beta*(rate-1)
    last -= np.sum(mass*last+incoming*extra,axis=-1,keepdims=True)
    Z = np.stack([-rate, 2*h*(1-rate)-S*S+delta*n, -k*n, last],axis=-1)
    return Z@np.linalg.inv(V)


def model(u,g):
    x = u[...,:4]
    y = S*S/x
    p = masses(x,u[...,4:6])
    q = masses(y,u[...,6:8])
    r = q*S/x
    angle = u[...,8,None]
    contrast = np.cos(angle)*BASIS[:,0]+np.sin(angle)*BASIS[:,1]
    v = np.stack([p,r],axis=-2)
    grouped = np.stack([v[...,:2].sum(axis=-1),v[...,2:].sum(axis=-1)],axis=-1)
    rhs = (v@contrast[...,None])
    bias = np.linalg.solve(grouped,rhs)[...,0]
    n = contrast-np.repeat(bias,2,axis=-1)
    z = n*S/x
    w = p*x
    t = q*y
    a = block(x,p,t,n,g,u[...,9:14])
    b = block(y,q,w,z,g,u[...,14:])
    return x,y,p,q,n,z,a,b


def evaluate(u,g):
    x,y,p,q,n,z,T,H = model(u,g)
    def flow(T,w):
        return w[...,II]*T[...,II,JJ],w[...,JJ]*T[...,JJ,II]
    r,t = flow(T,p)
    j,k = flow(H,q)
    f = np.concatenate([p*x,r,j],axis=-1)
    b = np.concatenate([q*y,t,k],axis=-1)
    eta = 1.e-14
    aa = np.where(f.real>eta,f,eta)
    bb = np.where(b.real>eta,b,eta)
    cost = (.5*np.sum((aa-bb)*np.log(aa/bb),axis=-1)
            +1.e4*np.sum((f-aa)**2+(b-bb)**2,axis=-1))
    guards = np.concatenate([f,b,p,q],axis=-1)
    return cost, guards


def initial(g,ang,k0,frac):
    h = 1+g
    return np.array([.4,.4,1.6,1.6,*frac,*frac,ang]+[0.,h+k0,h+k0,0.,0.]*2)


def bounds(g):
    h = 1+g
    return [(.18,.75)]*2+[(1.03,2.6)]*2+[(.001,.999)]*4+[(-10,10)]+[
            (-50.,50.),(.1,500.),(.1,500.),(-150.,150.),(-200.,200.)]*2


class Problem:
    def __init__(self,g,scale):
        self.g = g
        self.scale = scale
        self.last = None

    def call(self,x):
        if self.last is None or not np.array_equal(x,self.last):
            self.last = x.copy()
            arg = np.r_[x[None,:],x[None,:]+1.e-20j*np.eye(len(x))]
            cost,guard = evaluate(arg,self.g)
            self.res = (self.scale*(cost[0].real-ref(self.g)),
                        self.scale*cost[1:].imag*1.e20,guard[0].real-1.e-9,
                        guard[1:].imag.T*1.e20)
        return self.res


def ref(g):
    return 2*D*(np.arctanh(D)+np.arctanh(D/g))


def solve(g,ang,k0,frac,seed,amount,scale=1.,iters=400):
    base = initial(g,ang,k0,frac)
    rng = np.random.default_rng(seed)
    step = rng.normal(size=19)*amount
    step *= np.array([.23,.23,1,1,1,1,1,1,.5]+[2,2,2,1,1]*2)
    step[4:8] *= np.minimum(base[4:8],1-base[4:8])
    init = base+step
    problem = Problem(g,scale)
    r = minimize(lambda x:problem.call(x)[:2],init,jac=True,method="SLSQP",
                 constraints=[dict(type='ineq',fun=lambda x:problem.call(x)[2],
                                   jac=lambda x:problem.call(x)[3])],
                 bounds=bounds(g),options=dict(ftol=1.e-13,maxiter=iters))
    cost,guard = evaluate(r.x,g)
    rec = dict(g=g,ang=ang,k0=k0,frac=frac,seed=seed,amount=amount,scale=scale,
               iters=iters,initial=init.tolist(),candidate=r.x.tolist(),nit=r.nit,
               message=r.message,margin=float(min(guard)),cost=float(cost),gap=float(cost-ref(g)))
    print(seed,g,ang,k0,frac,amount,r.nit,"%.9g"%rec['gap'],"%.4g"%rec["margin"],flush=True)
    return rec


if __name__=="__main__":
    data = []
    for g in [2.4,2.385,2.2,1.5]:
        for j,(k0,frac,amt) in enumerate([
            (1.,[.5,.5],.03),(10.,[.12,.18],.08),(50.,[.08,.92],.05)]):
            for i,ang in enumerate([0.,.4,1.4,2.4]):
                data.append(solve(g,ang,k0,frac,8901+4*j+i,amt))
    Path(__file__).with_name("asymmetric.json").write_text(
        json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
