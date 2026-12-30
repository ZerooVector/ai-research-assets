"""Optimize combinations of two one-dimensional drift tests. Floating only."""
from pathlib import Path
import json
import sys
import numpy as np
import cvxpy as cp
from time import perf_counter
from dual_search import worst,mesh
from enlarge import seed
from path_search import obj


def block(n,lam,base,weight,a,omega,controls):
    x = mesh(n,lam) if lam<36 else mesh2(n,lam)
    h = np.diff(x)
    d = (lam+3)/a
    mul = cp.multiply
    A,B,H = (cp.Variable(n+1) for _ in range(3))
    al,ar,pl,pr = (cp.Variable(n) for _ in range(4))
    m,w = cp.Variable(),cp.Variable()
    Am = A[:-1]+mul(h,al)/2
    ql,qm,qr = A[:-1]-2*pl,Am-pl-pr,A[1:]-2*pr
    con = [A[0]==0,B[0]==0,H>=1e-7,H<=4*weight-1e-7,
           cp.diff(A)==mul(h,(al+ar)/2),
           cp.diff(B)==mul(h,(ql+qm+qr)/3)]
    dh = mul(cp.diff(H),1/h)
    for v,g,p in [(H[:-1],al,pl),(H[1:],ar,pr)]:
        z = cp.Variable(n)
        con += [cp.SOC(z+v,cp.vstack([dh,z-v]),axis=0),
                cp.SOC(g-z+weight-v/4,cp.vstack([2*p,g-z-weight+v/4]),axis=0)]
    X = np.r_[x,x[:-1]+h/3,x[1:]-h/3]
    def prod(y):
        return cp.hstack([mul(y,A),(2*mul(y[:-1],Am)+mul(y[1:],A[:-1]))/3,
                          (2*mul(y[1:],Am)+mul(y[:-1],A[1:]))/3])
    bb = cp.hstack([B,B[:-1]+mul(h,ql)/3,B[1:]-mul(h,qr)/3])
    hh = cp.hstack([H,(2*H[:-1]+H[1:])/3,(2*H[1:]+H[:-1])/3])
    N = len(X)
    K,U,V = (cp.Variable(N) for _ in range(3))
    con += [K==prod(lam*x-d-a)+m*X+omega*hh,
            U==bb+w*X-hh/2,V==prod(x+d)-bb-hh/2]
    def read():
        return dict(n=n,lam=lam,base=0.,x=x.tolist(),A0=float(A.value[0]),B0=float(B.value[0]),
                    H=H.value.tolist(),pl=pl.value.tolist(),pr=pr.value.tolist(),
                    al=al.value.tolist(),ar=ar.value.tolist(),m=float(m.value),w=float(w.value))
    controls.append(con)
    return X,K,U,V,w,read


def mesh2(n,lam):
    a = 19/21
    d = (lam+3)/a
    end = (d+a)/lam
    l = int(n*.16)
    return np.r_[-d+(-1.75+d)*(1-np.expm1(np.linspace(4,0,l+1)[:-1])/np.expm1(4)),
                 np.linspace(-1.75,end,n-l+1)]


def witness(lam,rec):
    n = len(rec['mass'])
    z,m = seed(n,rec)
    d = obj(z,m,True,True)
    a = 19/21
    w = (lam+3)/a
    C = (1+lam)*w+a
    f = d['f']
    x,y = [C*(f@((f.T@d[key])/(lam+d['lam'])))/d[key]-w for key in ('b','c')]
    return x,y,.5*np.log(d['r']/d['t'])


def solve(n,lam,nu,reverse,rounds=21):
    tic = perf_counter()
    a = 19/21
    omega = 2-np.sqrt(1-a*a)
    eta = cp.Variable()
    u,c,k,D,L = [cp.Variable() for _ in range(5)]
    controls = []
    x,K,U,V,w,read = block(n,lam,0.,eta,a,omega,controls)
    y,G,S,T,b,write = block(n,nu,0.,1-eta,a,omega,controls)
    if reverse:
        S,T = T,S
    con = [eta>=.001,eta<=.999,D>=1e-6,L<=10,L>=-10] + sum(controls,[])
    if not reverse:
        con += [L==0]
    value = -(k+u+c+a*(w+b)+D*(1-a*a))+L
    N = len(x)
    assert N==len(y)
    near = {}
    path = Path(__file__).resolve().parent/'families.json'
    if not path.is_file():
        import path_search
        path = Path(path_search.__file__).parent/'families.json'
    ref = json.loads(path.read_bytes())[-1]
    xw,yw,angle = witness(lam,ref)
    zw,vw,_ = witness(nu,ref)
    extra = (-1.6,-1.1,0.,1.1,1.6)
    for A,B,C in [(xw, vw if reverse else zw,angle),(yw,zw if reverse else vw,-angle)]:
        for i in range(N):
            j = np.argmin(abs(A-x[i]))
            t = np.argmin(abs(y-B[j]))
            near.setdefault(i*N+t,set()).update([round(float(C[j]),4)])
            j = np.argmin(abs(B-y[i]))
            t = np.argmin(abs(x-A[j]))
            near.setdefault(t*N+i,set()).update([round(float(C[j]),4)])
    for i in range(N):
        for z in [i*N,i*N+n,i,n*N+i]:
            near.setdefault(z,set()).update(extra)
    hist = []
    for step in range(rounds):
        idx = np.array(sorted(near))
        i,j = idx//N,idx%N
        pos = np.repeat(np.arange(len(idx)),[len(near[t]) for t in idx])
        ang = np.concatenate([sorted(near[t]) for t in idx])
        R = cp.Variable(len(idx))
        aa,bb = U[i]+S[j]+u,V[i]+T[j]+c
        kk = K[i]+G[j]+k+L*(x[i]*y[j])
        cuts = [cp.SOC(D+kk,cp.vstack([2*R,D-kk]),axis=0),
                cp.multiply(np.exp(ang),aa[pos])+cp.multiply(np.exp(-ang),bb[pos])
                +4*ang*np.sinh(ang)+2*R[pos]>=0]
        prob = cp.Problem(cp.Maximize(value),con+cuts)
        prob.solve(solver='CLARABEL',max_iter=180,tol_gap_abs=2e-10,tol_gap_rel=1e-10,
                   tol_feas=2e-10)
        if not np.isfinite(prob.value):
            raise RuntimeError(prob.status)
        aa = U.value[:,None]+S.value+u.value
        bb = V.value[:,None]+T.value+c.value
        kk = K.value[:,None]+G.value+k.value+L.value*np.outer(x,y)
        z,g = worst(aa.ravel(),bb.ravel())
        risk = np.minimum(g,0)**2/(4*D.value)-kk.ravel()
        est = float(prob.value)*.35
        hist.append(dict(step=step,active=len(idx),cuts=len(ang),estimate=est,status=prob.status,
                         defect=float(max(risk)),eta=float(eta.value),L=float(L.value)))
        print(lam,nu,reverse,step,len(idx),len(ang),'%.10f'%est,'risk %.3g'%max(risk),
              'eta %.3f'%eta.value,'L %.5g'%L.value,round(perf_counter()-tic,1),flush=True)
        if max(risk)<2e-8:
            break
        for t in idx[risk[idx]>2e-9]:
            near[t].add(float(z[t]))
        # Row generation, including records that are almost tied.
        novel = risk.copy()
        novel[idx] = -np.inf
        M = novel.reshape(N,N)
        top = np.unique(np.r_[np.arange(N)*N+M.argmax(axis=1),M.argmax(axis=0)*N+np.arange(N)])
        for t in top[novel[top]>1e-8]:
            near[t] = {float(z[t])}
    return dict(forward=read(),other=write(),reverse=bool(reverse),
                eta=float(eta.value),constant=dict(k=float(k.value),u=float(u.value),
                c=float(c.value),D=float(D.value),L=float(L.value)),history=hist)


if __name__=="__main__":
    dest = Path(sys.argv[1])
    n,lam,nu,rev = map(float,sys.argv[2:])
    rec = solve(int(n),lam,nu,bool(rev))
    with dest.open('x',encoding='utf8',newline='\n') as f:
        json.dump(rec,f,indent=2)
        f.write('\n')
