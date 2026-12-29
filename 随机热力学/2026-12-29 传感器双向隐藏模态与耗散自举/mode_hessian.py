"""Second variation at a split reference model. No fitting of word probabilities."""
import numpy as np
from asymmetric import (D,S,model,initial,evaluate,II,JJ,ref)
from scipy.linalg import eigh
import json
from pathlib import Path


def equilibrium(g,angle,speed,fractions):
    # At exactly repeated rates each low/high class is lumpable.
    # Two outgoing blocks between the classes must be proportional to one
    # another after weighting by the equilibrium mass. Keep rank-one reset.
    # Choose last-column coefficients to realize the reset construction.
    u = initial(g,angle,speed,fractions)
    x,y,p,q,n,z,T,H = model(u,g)
    for start,c,t,w,v in ((9,x,T,p,n),(14,y,H,q,z)):
        k = 1+g+speed
        # The extra column in T is a raw contrast, centered by block.
        m = np.array([v[2]-v[3],v[3]-v[2],v[1]-v[0],v[0]-v[1]])/2
        f = np.repeat([w[:2]@m[:2]/sum(w[:2]),w[2:]@m[2:]/sum(w[2:])],2)
        # T m = -k*(m-f) + T f
        r = k*f+t@f
        u[start+4] = (r[2]-r[0])/(c[2]-c[0])
    cost,w = evaluate(u,g)
    assert abs(cost-ref(g))<2.e-11 and min(w)>0,(u,cost,min(w),ref(g))
    return u


def grad(x,g):
    n = len(x)
    return evaluate(x+1.e-20j*np.eye(n),g)[0].imag*1.e20


def inspect(u,g):
    # Use full first derivatives for pair ratios, and differentiate
    # the aggregated currents in the base affinity term separately.
    idx = np.array([0,1,2,3,4,5,6,7,9,12,13,14,17,18])
    steps = np.eye(len(u))[idx]
    cols = evaluate(u+1.e-20j*steps,g)[1]
    da,db = cols[:,:16].imag*1.e20,cols[:,16:32].imag*1.e20
    a,b = cols[0,:16].real,cols[0,16:32].real
    dd = da/a-db/b
    H = (dd*(a+b))@dd.T*.5
    # Coefficient of each directed change in flow at the reference.
    coeff1 = .5*(np.log(a/b)+1-b/a)
    coeff2 = .5*(np.log(b/a)+1-a/b)
    coeff = np.r_[coeff1,coeff2]
    # Complex polarization gives O(t**2) errors without subtraction of O(1).
    def terms(step):
        v = u[None,None,:]+step*steps[:,None,:]+1.e-19j*steps[None,:,:]
        _,M = evaluate(v,g)
        return M[:,:,:32].imag@coeff*1.e19
    def cv(eps):
        return (terms(eps)-terms(-eps))/(2*eps)
    h = (4*cv(1.e-5)-cv(2.e-5))/3
    F = H+(h+h.T)*.5
    val,vec = eigh(F)
    return val,vec,idx


def scan():
    rows = []
    for g in [1.5,2.2,2.385,2.4,3.]:
        for speed in [.05,1.,10.,100.]:
            for fractions in [[.5,.5],[.1,.8],[.02,.05]]:
                for angle in np.pi*np.arange(12)/12:
                    u = equilibrium(g,angle,speed,fractions)
                    val,vec,idx = inspect(u,g)
                    k = np.argmin(val)
                    # Null modes remain. A negative eigenvalue must be checked independently.
                    rows.append(dict(g=g,angle=float(angle),speed=speed,fractions=fractions,
                                     values=val.tolist(),max_grad=float(max(abs(grad(u,g)))),
                                     direction=vec[:,k].tolist(),index=idx.tolist(),base=u.tolist()))
    return rows


if __name__=="__main__":
    rows = scan()
    print(len(rows))
    for g in sorted(set(v["g"] for v in rows)):
        xx = [r for r in rows if r["g"]==g]
        print(g,min(v["values"][0] for v in xx),max(v["max_grad"] for v in xx))
    Path(__file__).with_name("mode_hessian.json").write_text(
        json.dumps(rows,indent=2)+"\n",encoding="utf8",newline="\n")
