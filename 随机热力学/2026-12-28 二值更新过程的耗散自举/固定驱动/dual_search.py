"""Bernstein controls for the arbitrary-graph dual. Only dual_check.py verifies a bound."""
import sys
import json
from pathlib import Path
import numpy as np
import cvxpy as cp
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'后续研究'))
from pair_search import worst


def mesh(n,lam):
    a = 19/21
    d = (lam+3)/a
    end = (d+a)/lam
    l = int(n*.1)
    r = int(n*.05)
    # Locate shorter intervals near the positive turning point.
    return np.r_[-d+(-1.75+d)*(1-np.expm1(np.linspace(3,0,l+1)[:-1])/np.expm1(3)),
                 np.linspace(-1.75,1.18,n-l-2*r+1)[:-1],
                 np.linspace(1.18,min(end-.003,1.28),r+1)[:-1],
                 np.linspace(min(end-.003,1.28),end,r+1)]


def solve(n,lam,base=0.,rounds=17):
    tic = perf_counter()
    a = 19/21
    d = (lam+3)/a
    L = 2-np.sqrt(1-a*a)
    x = mesh(n,lam)
    h = np.diff(x)
    mul = cp.multiply
    A,B,H = (cp.Variable(n+1) for _ in range(3))
    al,ar,pl,pr = (cp.Variable(n) for _ in range(4))
    u,w,c,m,k,D = (cp.Variable() for _ in range(6))
    Am = A[:-1]+mul(h,al)/2
    ql,qm,qr = A[:-1]-2*pl,Am-pl-pr,A[1:]-2*pr
    con = [A[0]==0,B[0]==0,D>=1e-5,H>=base+1e-7,H<=4-1e-8,
           cp.diff(A)==mul(h,(al+ar)/2),
           cp.diff(B)==mul(h,(ql+qm+qr)/3)]
    dh = mul(cp.diff(H),1/h)
    for v,g,p in [(H[:-1],al,pl),(H[1:],ar,pr)]:
        z = cp.Variable(n)
        con += [cp.SOC(z+v-base, cp.vstack([dh,z-v+base]),axis=0),
                cp.SOC(g-z+1-v/4, cp.vstack([2*p,g-z-1+v/4]),axis=0)]
    # Cubic Bernstein control points in knot, 1/3, 2/3 order.
    X = np.r_[x,x[:-1]+h/3,x[1:]-h/3]
    def prod(y):
        return cp.hstack([mul(y,A),(2*mul(y[:-1],Am)+mul(y[1:],A[:-1]))/3,
                          (2*mul(y[1:],Am)+mul(y[:-1],A[1:]))/3])
    bb = cp.hstack([B,B[:-1]+mul(h,ql)/3,B[1:]-mul(h,qr)/3])
    hh = cp.hstack([H,(2*H[:-1]+H[1:])/3,(2*H[1:]+H[:-1])/3])
    N = len(X)
    K,U,V,R = (cp.Variable(N) for _ in range(4))
    con += [K==prod(lam*x-d-a)+m*X+k+L*hh,
            U==bb+u+w*X-hh/2,V==prod(x+d)-bb+c-hh/2,
            cp.SOC(D+K,cp.vstack([2*R,D-K]),axis=0)]
    val = -(k+u+a*w+c+(1-a*a)*D)
    idx = np.arange(N)
    angles = [list([-2.,-1.5,0.,1.5,2.]) for _ in idx]
    history = []
    for step in range(rounds):
        pts = np.repeat(idx,[len(v) for v in angles])
        z = np.concatenate(angles)
        extra = [mul(np.exp(z),U[pts])+mul(np.exp(-z),V[pts])+4*z*np.sinh(z)+2*R[pts]>=0]
        prob = cp.Problem(cp.Maximize(val),con+extra)
        prob.solve(solver="CLARABEL",max_iter=180,tol_gap_abs=1e-10,tol_gap_rel=5e-12,
                   tol_feas=1e-11)
        if not np.isfinite(prob.value):
            raise RuntimeError(prob.status)
        ang,g = worst(U.value,V.value)
        risk = np.minimum(g,0)**2/(4*D.value)-K.value
        obj = float(prob.value)*.35
        history.append(dict(step=step,cuts=len(z),status=prob.status,
                            estimate=obj,max_defect=float(max(risk))))
        print(lam,n,base,step,len(z),prob.status,'%.11f'%obj,'defect=%.4g'%max(risk),
              round(perf_counter()-tic,1),flush=True)
        if max(risk)<5e-9 or step==rounds-1:
            break
        for l in idx[risk>1e-9]:
            if min(abs(ang[l]-y) for y in angles[l])>1e-9:
                angles[l].append(float(ang[l]))
    values = dict(zip("uwcmkD",[float(v.value) for v in (u,w,c,m,k,D)]))
    data = dict(n=n,lam=lam,base=base,history=history,values=values,x=x.tolist(),
                A0=float(A.value[0]),B0=float(B.value[0]),H=H.value.tolist(),
                pl=pl.value.tolist(),pr=pr.value.tolist(),al=al.value.tolist(),ar=ar.value.tolist())
    return data


if __name__ == "__main__":
    path = Path(sys.argv[1])
    n,lam = int(sys.argv[2]),float(sys.argv[3])
    base = float(sys.argv[4]) if len(sys.argv)>4 else 0.
    data = solve(n,lam,base)
    with path.open('x',encoding='utf8',newline='\n') as f:
        json.dump(data,f,indent=2)
        f.write('\n')
