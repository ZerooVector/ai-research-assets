"""Couple a future X and a past Y across each visible edge, before summation."""
import sys
import json
from pathlib import Path
import cvxpy as cp
import numpy as np
from search import worst


def solve(n, lam, drive, gamma=.5, rounds=30, inward=0):
    assert 0 < gamma < 1 and inward in (0,1)
    a = .6
    d = (1+2*drive+lam)/a
    hi = (d+a)/lam
    size = n//6
    x = np.r_[hi-.6*np.expm1(np.linspace(np.log1p((hi+d)/.6),
              np.log1p((hi+2.1)/.6),size+1))[:-1],np.linspace(-2.1,hi,n-size+1)]
    dx = np.diff(x)
    N = n+1
    A, B, H, U, V, K, G, J = (cp.Variable(N) for _ in range(8))
    p = cp.Variable(n)
    u,w,c,m,k,D,L,M = (cp.Variable() for _ in range(8))
    mul = cp.multiply
    da, dh = cp.diff(A), mul(cp.diff(H), 1/dx)
    l, r = cp.Variable(n), cp.Variable(n)
    bu, bv, bk = cp.Variable(N), cp.Variable(N), cp.Variable(N)
    con = [D>=1e-5, B[0]==0, H>=1e-5, H<=4-1e-5,
           da==mul(dx,(l+r)/2),
           cp.diff(B)==mul(dx,A[:-1]-2*p+mul(dx,(2*l+r)/6)),
           K==mul(lam*x-d-a,A)+m*x+k+(1+drive-np.sqrt(drive**2-a*a))*H-bk,
           U==B+u+w*x-H/2-bu-G, V==mul(x+d,A)-B+c-H/2-bv-J,
           bv>=0,bk>=0]
    con += [M <= .04, M >= -.04, G<=.8, G>=-.8, J<=.8, J>=-.8]
    if not inward:
        con.append(L==0)
    for h, slope, y in ((H[:-1],l,x[:-1]), (H[1:],r,x[1:])):
        z = cp.Variable(n)
        con += [cp.SOC(z+h,cp.vstack([dh,z-h]),axis=0),
                cp.SOC(slope-z+1-h/4,cp.vstack([2*p,slope-z-1+h/4]),axis=0)]
        for loss,expr in ((bu,slope),(bv,slope+mul((y+d)/dx,r-l)),
                          (bk,2*lam*slope+mul((lam*y-d-a)/dx,r-l))):
            con += [loss[1:]>=mul(dx**2/8,expr), loss[:-1]>=mul(dx**2/8,expr)]
    I,T = np.triu_indices(N)
    coeff = x[I]*x[T]
    edge = set(np.flatnonzero((I==T)|(I==0)|(T==n)).tolist())
    if inward:
        X,Y = I,T
        nodes = set(np.flatnonzero((I==T)|(I==0)|(T==n)|
                    (np.abs(x[I]+x[T])<=np.r_[dx,dx[-1]][I]*.65)).tolist())
    else:
        X = Y = np.arange(N)
        nodes = set(X.tolist())
    val = -(k+u+a*w+c+(1-a*a)*D)+L-M
    angles, edges = {}, {}
    history = []
    def expand(active, angles):
        idx = np.array(sorted(active))
        for ix in idx:
            angles.setdefault(ix, [-2.,-1.,-.7,0.,.7,1.,2.])
        pos = np.repeat(np.arange(len(idx)), [len(angles[l]) for l in idx])
        z = np.clip(np.concatenate([angles[l] for l in idx]), -5., 5.)
        return idx,pos,z
    def new(active,angles,ids,risk,ang,i,j):
        for b in ids[risk[ids]>1.e-9]:
            if min(abs(ang[b]-y) for y in angles[b])>1.e-9:
                angles[b].append(float(ang[b]))
        sc = risk.copy()
        sc[ids] = -np.inf
        for sub in (i,j):
            maximum = np.full(N,-np.inf)
            np.maximum.at(maximum,sub,sc)
            for b in np.flatnonzero((sc>1.e-9)&(sc==maximum[sub])):
                active.add(b)
                angles[b] = [-1.,0.,1.,float(ang[b])]
    for step in range(rounds):
        idx,pos,z = expand(nodes,angles)
        i,j = X[idx],Y[idx]
        if inward:
            aa,bb,kk = (U[i]+V[j])/2,(V[i]+U[j])/2,(K[i]+K[j])/2+L*(x[i]*x[j])
        else:
            aa,bb,kk = U,V,K
        R = cp.Variable(len(idx))
        extra = [cp.SOC(D+kk, cp.vstack([2*R,D-kk]),axis=0),
                 mul(1+np.tanh(z),aa[pos])+mul(1-np.tanh(z),bb[pos])+gamma*2*z*np.tanh(z)+mul(2/np.cosh(z),R[pos])>=0]
        ed,ep,ez = expand(edge,edges)
        ei,ej = I[ed],T[ed]
        # Average the (Y_i,X_j) and (Y_j,X_i) inequalities on an unordered visible pair.
        ea = (G[ei]+G[ej])/2+M*coeff[ed]
        eb = (J[ei]+J[ej])/2
        extra += [mul(1+np.tanh(ez),ea[ep])+mul(1-np.tanh(ez),eb[ep])+
                  (1-gamma)*2*ez*np.tanh(ez)>=0]
        prob = cp.Problem(cp.Maximize(val),con+extra)
        prob.solve(solver="CLARABEL",max_iter=180,tol_gap_abs=1e-9,tol_gap_rel=1e-10,tol_feas=1e-10)
        if not np.isfinite(prob.value):
            raise RuntimeError(prob.status)
        if inward:
            aa,bb = (U.value[I]+V.value[T])/2,(V.value[I]+U.value[T])/2
            kk = (K.value[I]+K.value[T])/2+L.value*coeff
        else:
            aa,bb,kk = U.value,V.value,K.value
        ang,g = worst(2*aa/gamma,2*bb/gamma)
        risk = np.minimum(g*gamma/2,0)**2/(4*D.value)-kk
        ea = (G.value[I]+G.value[T])/2+M.value*coeff
        eb = (J.value[I]+J.value[T])/2
        angle,f = worst(2*ea/(1-gamma),2*eb/(1-gamma))
        erisk = -f*(1-gamma)/2/(np.exp(angle)+np.exp(-angle))
        obj = float(prob.value)
        history.append(dict(step=step,active_nodes=len(idx),active_edges=len(ed),cuts=len(z)+len(ez),
                            status=prob.status,estimate=obj, L=float(L.value),M=float(M.value),
                            max_defect=float(max(risk)),edge_defect=float(max(erisk))))
        print(step,len(idx),len(ed),prob.status,'%.10f'%obj,
              'M=%.5g'%M.value,'defect=%.4g/%.4g'%(max(risk),max(erisk)),flush=True)
        if max(max(risk),max(erisk))<1e-7 or step==rounds-1:
            break
        new(nodes,angles,idx,risk,ang,X,Y)
        new(edge,edges,ed,erisk,angle,I,T)
    values = dict(zip("uwcmkDLM",[float(z.value) for z in (u,w,c,m,k,D,L,M)]))
    data = dict(drive=drive,mode="edge",gamma=gamma,inward=inward,n=n,lam=lam,history=history,
                values=values,x=x.tolist(),A=A.value.tolist(),H=H.value.tolist(),p=p.value.tolist(),
                G=G.value.tolist(),J=J.value.tolist(),left=l.value.tolist(),right=r.value.tolist())
    Path(f"edge_{drive}_{n}_{lam}_{gamma}_{inward}.json").write_text(json.dumps(data,indent=2)+"\n", encoding='utf8', newline='\n')


if __name__ == '__main__':
    solve(int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]),inward=int(sys.argv[5]))
