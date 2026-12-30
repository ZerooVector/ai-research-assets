"""Numerical two-frequency drift search. z=(1-tau)x_lam+tau*x_nu; y=x_nu."""
import json, sys
from pathlib import Path
import cvxpy as cp
import numpy as np
from time import perf_counter
from dual_search import worst
from slack import path
import path_search


def make(n,lam,nu,tau):
    a = 19/21
    L = 2-np.sqrt(1-a*a)
    d = (lam+3)/a
    e = (nu+3)/a
    c0 = tau*(nu-lam)
    d0 = (1-tau)*d+tau*e
    ymin,ymax = -e,(e+a)/nu
    tlo,thi = -d,(d+a)/lam
    lo = min(tau*ymin,tau*ymax)+min((1-tau)*tlo,(1-tau)*thi)
    end = max(tau*ymin,tau*ymax)+max((1-tau)*tlo,(1-tau)*thi)
    l = int(n*.08)
    r = int(n*.06)
    rec = json.loads((Path(path_search.__file__).parent/'families.json').read_bytes())[-1]
    _,_,_,_,_,xx,_,rr,tt = path(rec,lam)
    y = path(rec,nu)[5]
    z = (1-tau)*xx+tau*y
    top = z.max()
    ix = np.linspace(0,1,l+1)
    x = np.r_[lo+(-1.75-lo)*(1-np.expm1(3*(1-ix[:-1]))/np.expm1(3)),
              np.linspace(-1.75,top-.1,n-l-2*r+1)[:-1],
              np.linspace(top-.1,top+.01,r+1)[:-1],
              np.linspace(top+.01,end,r+1)]
    assert np.all(np.diff(x)>0)
    h = np.diff(x)
    mul = cp.multiply
    A,B,H = (cp.Variable(n+1) for _ in range(3))
    al,ar,pl,pr = (cp.Variable(n) for _ in range(4))
    u,w,c,m,k,D,E,C,m2,w2 = (cp.Variable() for _ in range(10))
    Am = A[:-1]+mul(h,al)/2
    ql,qm,qr = A[:-1]-2*pl,Am-pl-pr,A[1:]-2*pr
    F = E*nu+c0*C
    cost = cp.Variable()
    con = [A[0]==0,B[0]==0,D>=1e-5,H>=1e-6,H<=4-1e-7,
           F>=1.e-8,E>=1e-8,cp.SOC(cost+E,cp.hstack([2*C,cost-E])),
           cp.diff(A)==mul(h,(al+ar)/2),
           cp.diff(B)==mul(h,(ql+qm+qr)/3)]
    dh = mul(cp.diff(H),1/h)
    for v,g,p in [(H[:-1],al,pl),(H[1:],ar,pr)]:
        t = cp.Variable(n)
        con += [cp.SOC(t+v, cp.vstack([dh,t-v]),axis=0),
                cp.SOC(g-cost-t+1-v/4, cp.vstack([2*p,g-cost-t-1+v/4]),axis=0)]
    X = np.r_[x,x[:-1]+h/3,x[1:]-h/3]
    def prod(y):
        return cp.hstack([mul(y,A),(2*mul(y[:-1],Am)+mul(y[1:],A[:-1]))/3,
                          (2*mul(y[1:],Am)+mul(y[:-1],A[1:]))/3])
    bb = cp.hstack([B,B[:-1]+mul(h,ql)/3,B[1:]-mul(h,qr)/3])
    hh = cp.hstack([H,(2*H[:-1]+H[1:])/3,(2*H[1:]+H[:-1])/3])
    N = len(X)
    K,U,V,K1,U1,V1 = (cp.Variable(N) for _ in range(6))
    # Add C*y R_z + (C*z + E*y) R_y + (C*z*y+E*y*y/2)(r-t).
    con += [K==prod(lam*x-d0-a)+m*X+k+L*hh-C*(e+a)*X,
            U==bb+u+w*X-hh/2,V==prod(x+d0)-bb+c-hh/2+C*e*X,
            K1==c0*prod(np.ones_like(x))+C*((lam+nu)*X-d0-a)-E*(e+a)+m2,
            U1==C*X+w2,V1==C*(X+d0)+E*e]
    val = -(k+u+a*(w+w2)+c+(1-a*a)*D)
    def read():
        vals = dict(zip('uwcmkDECij',[float(t.value) for t in (u,w,c,m,k,D,E,C,m2,w2)]))
        return dict(n=n,lam=lam,nu=nu,tau=tau,values=vals,x=x.tolist(),
                    A0=float(A.value[0]), B0=float(B.value[0]), H=H.value.tolist(),
                    pl=pl.value.tolist(),pr=pr.value.tolist(),al=al.value.tolist(),ar=ar.value.tolist())
    close = np.argmin(np.abs(X[:,None]-z),axis=1)
    return con,val,N,K,U,V,K1,U1,V1,D,E,F,read,(rr[close],tt[close],y[close]),(ymin,ymax)


def ycheck(Y,u,v,k,U,V,K,E,F,D):
    a = u+U*Y+E/2*Y*Y
    b = v+V*Y+E/2*Y*Y
    c = k+K*Y+F*Y*Y
    ang,g = worst(a,b)
    w = np.maximum(0,-g/(2*D))
    r,t = w*np.exp(ang),w*np.exp(-ang)
    risk = w*w*D-c
    new = -(K+U*r+V*t)/(2*F+E*(r+t))
    return risk,ang,new


def solve(n,lam,nu,tau,rounds=20):
    tic = perf_counter()
    con,val,N,K,U,V,K1,U1,V1,D,E,F,read,guess,lim = make(n,lam,nu,tau)
    idx = np.arange(N)
    u,t,y = guess
    ang = .5*np.log(u/t)
    # Each node receives a sequence of boundary-rate directions. Eliminate
    # the secondary coordinate exactly by minimization for those rates.
    pts = [idx for _ in range(6)]
    rates = [(np.ones(N)*a,np.ones(N)*b) for a,b in [(0,0),(1,1),(2,.1),(.1,2),(1.2,.1)]]
    rates += [(u,t)]
    hist = []
    for step in range(rounds):
        i = np.concatenate(pts)
        r,t = (np.concatenate(v) for v in zip(*rates))
        ent = (r-t)*np.log(np.where(r>0,r,1)/np.where(t>0,t,1))
        A = K[i]+cp.multiply(r,U[i])+cp.multiply(t,V[i])+D*(r*t)+ent
        B = K1[i]+cp.multiply(r,U1[i])+cp.multiply(t,V1[i])
        G = F+E*((r+t)/2)
        cuts = [cp.SOC(A+G,cp.vstack([A-G,B]),axis=0)]
        prob=cp.Problem(cp.Maximize(val),con+cuts)
        prob.solve(solver='CLARABEL',max_iter=160,tol_gap_abs=1e-10,tol_feas=1e-10,tol_gap_rel=5e-11)
        if not np.isfinite(prob.value):
            raise RuntimeError(prob.status)
        d = float(D.value)
        e = float(E.value)
        f = float(F.value)
        seeds = np.vstack([y,np.zeros(N),np.ones(N)*-1.5,np.ones(N)*1.5,
                          -K1.value/(2*f),-U1.value/e,-V1.value/e])
        data = U.value,V.value,K.value,U1.value,V1.value,K1.value,e,f,d
        for _ in range(12):
            risk,angle,seeds = ycheck(seeds,*data)
        choice = np.argmax(risk,axis=0)
        yy = seeds[choice,idx]
        risk,angle,_ = ycheck(yy,*data)
        g = (U.value+U1.value*yy+e/2*yy**2)*np.exp(angle)+(V.value+V1.value*yy+e/2*yy**2)*np.exp(-angle)+4*angle*np.sinh(angle)
        w = np.maximum(0,-g/(2*d))
        rr,tt = w*np.exp(angle),w*np.exp(-angle)
        est = float(prob.value)*.35
        hist.append(dict(step=step,cuts=len(i),status=prob.status,estimate=est,risk=float(max(risk))))
        print(n,lam,nu,tau,step,len(i),'%.10f'%est,'risk %.2g'%max(risk),
              'E %.4g C %.4g'%(e,Cval(read())),round(perf_counter()-tic,1),flush=True)
        if max(risk)<2e-8:
            break
        q = idx[risk>2e-9]
        pts.append(q)
        rates.append((rr[q],tt[q]))
    return dict(**read(),history=hist)


def Cval(rec):
    return rec['values']['C']


if __name__=='__main__':
    dest = Path(sys.argv[1])
    n,lam,nu,tau = map(float,sys.argv[2:])
    out = solve(int(n),lam,nu,tau)
    with dest.open('x',encoding='utf8',newline='\n') as f:
        json.dump(out,f,indent=2)
        f.write('\n')
