"""Sensor dual candidates. Adapted from the public question 17 pair_search.py."""
from pathlib import Path
import json
import sys
import cvxpy as cp
import numpy as np


def worst(u, v):
    lo = np.zeros_like(u)
    t, b = np.minimum(u, v), np.maximum(u, v)
    hi = np.maximum(3., 1 + np.abs(t)/2 + np.log1p(np.abs(b)))
    for _ in range(36):
        z = (lo+hi)/2
        side = t+2*z+2 + np.exp(-2*z)*(2*z-2-b) < 0
        lo, hi = np.where(side, z, lo), np.where(side, hi, z)
    z = np.minimum(hi, 60)*np.where(u<=v, 1., -1.)
    return z, u*np.exp(z)+v*np.exp(-z)+4*z*np.sinh(z)


def solve(n, lam, mode, drive, rounds=22, quadratic=False, focus=False, base=0):
    assert mode in ('plain','moment','pair','switch','joint') and lam>0
    assert 0<=base<4 and (not base or (quadratic and mode=="plain"))
    a = 3/5
    d = (1+2*drive+lam)/a
    hi = (d+a)/lam
    x = hi-.6*np.expm1(np.linspace(np.log1p((hi+d)/.6),0,n+1))
    if focus:
        size = n//6
        x = np.r_[hi-.6*np.expm1(np.linspace(np.log1p((hi+d)/.6),
                  np.log1p((hi+2.1)/.6),size+1))[:-1],np.linspace(-2.1,hi,n-size+1)]
    dx = np.diff(x)
    N = n+1
    A, B, H, U, V, K, loss = (cp.Variable(N) for _ in range(7))
    p, t, s = (cp.Variable(n) for _ in range(3))
    u,w,c,m,k,D,L = (cp.Variable() for _ in range(7))
    mul = cp.multiply
    da, dh = cp.diff(A), mul(cp.diff(H), 1/dx)
    con = [D>=1e-5, B[0]==0, H>=base+1e-5, H<=4-1e-5,
           cp.diff(B)==mul(dx,(A[:-1]+A[1:])/2-2*p),
           da>=mul(dx,t+s), loss[1:]>=mul(dx,da)/8, loss[:-1]>=mul(dx,da)/8,
           K==mul(lam*x-d-a,A)+m*x+k+(1+drive-np.sqrt(drive**2-a*a))*H-2*lam*loss,
           U==B+u+w*x-H/2-loss, V==mul(x+d,A)-B+c-H/2-loss]
    for h in (H[:-1],H[1:]):
        con += [cp.SOC(t+h,cp.vstack([dh,t-h]),axis=0),
                cp.SOC(s+1-h/4,cp.vstack([2*p,s-1+h/4]),axis=0)]
    if quadratic:
        # Affine A' permits separate endpoint costs; keep p constant within a cell.
        l, r = cp.Variable(n), cp.Variable(n)
        bu, bv, bk = cp.Variable(N), cp.Variable(N), cp.Variable(N)
        con = con[:4] + [
            da==mul(dx,(l+r)/2),
            cp.diff(B)==mul(dx,A[:-1]-2*p+mul(dx,(2*l+r)/6)),
            K==mul(lam*x-d-a,A)+m*x+k+(1+drive-np.sqrt(drive**2-a*a))*H-bk,
            U==B+u+w*x-H/2-bu, V==mul(x+d,A)-B+c-H/2-bv,
            bv>=0,bk>=0]
        for h, slope, y in ((H[:-1],l,x[:-1]), (H[1:],r,x[1:])):
            z = cp.Variable(n)
            con += [cp.SOC(z+h-base,cp.vstack([dh,z-h+base]),axis=0),
                    cp.SOC(slope-z+1-h/4,cp.vstack([2*p,slope-z-1+h/4]),axis=0)]
            for loss,expr in ((bu,slope),(bv,slope+mul((y+d)/dx,r-l)),
                              (bk,2*lam*slope+mul((lam*y-d-a)/dx,r-l))):
                con += [loss[1:]>=mul(dx**2/8,expr), loss[:-1]>=mul(dx**2/8,expr)]
        left, right = l, r
    M = cp.Variable()
    con.append(M>=0 if mode in ("switch","joint") else M==0)
    U = U - cp.multiply(x*x,M)
    pair = mode in ('pair','joint')
    if pair:
        I,J = np.triu_indices(N)
        coeff = x[I]*x[J]
        active = set(np.flatnonzero((I==J)|(I==0)|(J==n)|
                     (np.abs(x[I]+x[J])<=np.r_[dx,dx[-1]][I]*.65)).tolist())
    else:
        I = J = np.arange(N)
        coeff = -x*x
        con += [L==0 if mode in ('plain','switch') else L>=0]
        active = set(I.tolist())
    val = -(k+u+a*w+c+(1-a*a)*D)+L+M
    angles = {}
    history = []
    for step in range(rounds):
        idx = np.array(sorted(active))
        for ix in idx:
            angles.setdefault(ix, [-3.,-2.,-1.,0.,1.,2.,3.])
        i,j = I[idx],J[idx]
        if pair:
            aa,bb,kk = (U[i]+V[j])/2,(V[i]+U[j])/2,(K[i]+K[j])/2
        else:
            aa,bb,kk = U,V,K
        kk = kk+L*coeff[idx]
        R = cp.Variable(len(idx))
        pos = np.repeat(np.arange(len(idx)), [len(angles[l]) for l in idx])
        z = np.concatenate([angles[l] for l in idx])
        extra = [cp.SOC(D+kk, cp.vstack([2*R,D-kk]),axis=0),
                 mul(np.exp(z),aa[pos])+mul(np.exp(-z),bb[pos])+2*z*np.sinh(z)+2*R[pos]>=0]
        prob = cp.Problem(cp.Maximize(val),con+extra)
        prob.solve(solver="CLARABEL",max_iter=180,tol_gap_abs=1e-9,tol_gap_rel=1e-10,tol_feas=1e-10)
        if not np.isfinite(prob.value):
            raise RuntimeError(prob.status)
        if pair:
            aa,bb = (U.value[I]+V.value[J])/2,(V.value[I]+U.value[J])/2
        else:
            aa,bb = U.value,V.value
        kk = (K.value[I]+K.value[J])/2+L.value*coeff
        ang,g = worst(2*aa,2*bb)
        g = g/2
        risk = np.minimum(g,0)**2/(4*D.value)-kk
        obj = float(prob.value)
        history.append(dict(step=step,active=len(idx),cuts=len(z),status=prob.status,
                            estimate=obj, L=float(L.value),max_defect=float(max(risk))))
        print(step,len(idx),len(z),prob.status,'%.10f'%obj,'L=%.5g'%L.value,
              'defect=%.4g'%max(risk),flush=True)
        if max(risk)<1e-7 or step==rounds-1:
            break
        for l in idx[risk[idx]>1e-8]:
            if min(abs(ang[l]-y) for y in angles[l])>1e-7:
                angles[l].append(float(ang[l]))
        if pair:
            sc = risk.copy()
            sc[idx] = -np.inf
            for sub in (I,J):
                maximum = np.full(N,-np.inf)
                np.maximum.at(maximum,sub,sc)
                for l in np.flatnonzero((sc>1e-8)&(sc==maximum[sub])):
                    active.add(l)
                    angles[l] = [-2.,0.,2.,float(ang[l])]
    values = dict(zip("uwcmkDL",[float(z.value) for z in (u,w,c,m,k,D,L)]))
    values["M"] = float(M.value) if mode in ("switch","joint") else 0
    data = dict(drive=drive,mode=mode,n=n,lam=lam,history=history,values=values,x=x.tolist(),
                A=A.value.tolist(),H=H.value.tolist(),p=p.value.tolist())
    if quadratic:
        data.update(left=left.value.tolist(),right=right.value.tolist())
    prefix = "quad_" if quadratic else ""
    if focus:
        prefix = "fine_"+prefix
    if base:
        prefix = f"split{base}_"+prefix
        data["base"] = base
    Path(f"cert_{drive}_{prefix}{mode}_{n}_{lam}.json").write_text(json.dumps(data,indent=2)+"\n",encoding='utf8',newline='\n')


if __name__=='__main__':
    solve(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],float(sys.argv[4]),quadratic='--quad' in sys.argv,
          focus='--focus' in sys.argv,base=float(sys.argv[sys.argv.index('--base')+1])
          if '--base' in sys.argv else 0)
