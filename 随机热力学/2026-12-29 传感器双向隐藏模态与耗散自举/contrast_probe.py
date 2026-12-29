"""Compare the quadratic form with the full model for centered contrasts."""
import json
from pathlib import Path
import numpy as np
from quadratic_probe import coeff
from mode_hessian import equilibrium
from asymmetric import model,evaluate,ref


def check(g,k,angle,direction):
    x0 = equilibrium(g,angle,k,[.5,.5])
    e = 1.e-20
    data = model(x0+1j*e*direction,g)
    terms = []
    residuals = []
    for i in range(2):
        x,y = data[i],data[1-i]
        p,q = data[2+i],data[3-i]
        T = data[6+i]
        R = (T.T*p[None,:])/p[:,None]
        cross = p[:2,None]*T[:2,2:]
        back = p[None,2:]*T[2:,:2].T
        dl = (cross.imag/cross.real-back.imag/back.real)/e
        interaction = dl-dl.mean(axis=0)-dl.mean(axis=1)[:,None]+dl.mean()
        residuals.append(.25*np.sum((cross.real+back.real)*interaction**2))
        j = q*y/p
        c = T@x+2*(1+g)*(x-1)+.64
        d = R@j+2*(1+g)*(j-1)+.64
        c1 = (x.imag/e)/x.real
        t1 = (j.imag/e)/j.real
        for l,sig in enumerate([-1,1]):
            def contrast(z):
                return (z[l*2]-z[l*2+1])/2
            n = np.array([contrast(t) for t in [c1,t1,c.imag/e,d.imag/e]])
            v = n@coeff(.6,g,k,sig*(-1)**i)@n
            terms.append(v)
    base = ref(g)
    def deriv(h):
        return (evaluate(x0+h*direction,g)[0]+evaluate(x0-h*direction,g)[0]-2*base)/(2*h*h)
    reduced = sum(terms)/4
    full = (4*deriv(1.e-4)-deriv(2.e-4))/3
    return dict(reduced=reduced,correlation=sum(residuals),full=full,
                error=full-reduced-sum(residuals))


if __name__=="__main__":
    rows = []
    for restricted in [False,True]:
        for i in range(12):
            rng = np.random.default_rng(i+205)
            u = rng.standard_normal(19)
            u[:4:2] = -u[1:4:2]
            if restricted:
                u[[8,10,11,12,15,16,17]] = 0
            rows.append(dict(seed=i+205,restricted=restricted,direction=u.tolist(),
                             **check(2.4,2.,.3,u)))
    for r in rows:
        print(r["seed"],r["restricted"],r["correlation"],r["error"])
    Path(__file__).with_name("contrast_probe.json").write_text(
        json.dumps(rows,indent=2)+"\n",encoding="utf8",newline="\n")
