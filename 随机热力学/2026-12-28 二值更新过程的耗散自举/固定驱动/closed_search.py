"""Search only. See closed_verify.py for the proof."""
import numpy as np
import cvxpy as cp
from pathlib import Path
import json


def root(B):
    u,v = np.full_like(B,-20.),np.full_like(B,30.)
    for _ in range(55):
        w = (u+v)/2
        cond = np.exp(-w)-1-w>B
        u,v = np.where(cond,w,u),np.where(cond,v,w)
    return np.exp((u+v)/2)


def generate(n):
    a = 19/21
    z = np.linspace(-1.577,1.106,n+1)
    G = -2*z-a*(1+z*z)
    t = 1-a*z
    A,B,c = (cp.Variable(n+1) for i in range(3))
    m,k = cp.Variable(),cp.Variable()
    h = np.diff(z)
    mu = cp.multiply
    da,db = mu(cp.diff(A),1/h),mu(cp.diff(B),1/h)
    con = [mu(G,A)-mu(np.maximum(t,0),c)>=k+z*m, c>=0]
    for b in (A[:-1],A[1:]):
        con.append(cp.SOC(da+1,cp.vstack([da-1,b-db]),axis=0))
    for y in [.02,.05,.1,.3,1.,6.,12.,25.,40.,75.]:
        con.append(c>=(1-y)*(B+np.log(y)))
    for step in range(15):
        prob = cp.Problem(cp.Maximize(k),con)
        prob.solve(solver="CLARABEL",tol_feas=1e-10,tol_gap_abs=1e-9,tol_gap_rel=1e-10,max_iter=200)
        y = root(B.value)
        defect = (1-y)*(B.value+np.log(y))-c.value
        print(n,step,prob.status,k.value*.35,defect.max(),A.value.min(),A.value.max(),
              B.value.min(),B.value.max(),m.value,flush=True)
        if defect.max()<1e-8:
            break
        con.append(c>=mu(1-y,B+np.log(y)))
    return dict(n=n, objective=float(k.value)*.35,slope=float(m.value),
                A=A.value.tolist(),B=B.value.tolist())


if __name__=='__main__':
    import sys
    for z in sys.argv[2:]:
        result = generate(int(z))
        path = Path(sys.argv[1])/f'closed_{z}.json'
        with path.open('x',encoding='utf8',newline='\n') as f:
            json.dump(result,f,indent=2)
            f.write('\n')
