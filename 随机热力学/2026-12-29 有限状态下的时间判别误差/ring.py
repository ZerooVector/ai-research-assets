"""Integer lattice cyclic designs. Searches are not part of the proof."""
import json
from pathlib import Path
from math import ceil
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from scipy.optimize import minimize
from lower import upstream, W, F

ROOT = Path(__file__).resolve().parent


def propose(x,number,n):
    # Midpoints of the solution to the high-resolution weighted L2 problem.
    # The estimate is taken from a public grid, independent of our verifier.
    p = upstream(F(x))
    t = np.array([i/1024 for i,w in p])
    w = np.array([v/W for i,v in p])
    u = np.tanh(t)
    A = (w**2*(1-u**2))**(1/3)
    target = np.cumsum(A)-.5*A
    targets = (np.arange(number)+.5)*A.sum()/number
    a = np.interp(targets,target,t)
    centers = np.rint(a*n).astype(int)
    assert np.min(np.diff(centers))>=1 and min(centers)<n<max(centers)
    cuts = (a[1:]+a[:-1])/2
    labels = np.searchsorted(cuts,t)
    weights = np.bincount(labels,weights=w,minlength=number)
    return centers,weights


def solve(x,n,idx,w,steps=8):
    h = np.arange(2*n+1)/n
    z = 2*h*np.tanh(h)
    s = 1/np.cosh(h)
    A = next_fast_len(72*n)
    arg = np.pi*np.arange(A//2+1)/A
    exp0 = np.exp(-1/n)
    G = (1-exp0**2)/((1-exp0)**2+4*exp0*np.sin(arg)**2)
    def objective(ind,val,all_nodes=False):
        a = np.zeros(A)
        a[ind] = s[ind]*val
        b = irfft(G*np.exp(x*(rfft(a).real-1)),n=A)
        grad = x*b[:len(h)]*s
        if all_nodes:
            return b[0],grad
        return b[0],grad[ind]
    def tune(ind,w):
        rows = np.array([np.ones(len(w)),z[ind]-z[n]])
        w = w+rows.T@np.linalg.solve(rows@rows.T,[1.-sum(w),-rows[1]@w])
        opt = minimize(lambda w:objective(ind,w),w,jac=True,method="SLSQP",
                       constraints=[dict(type='eq',fun=lambda p:rows@p-[1,0],jac=lambda p:rows)],
                       bounds=[(1.e-8,1.)]*len(w),
                       options=dict(ftol=2.e-15,maxiter=160))
        return opt
    hist = []
    for j in range(steps+1):
        res = tune(idx,w)
        w = res.x.copy()
        B,D = objective(idx,w,True)
        hist.append(dict(nodes=idx.tolist(),weights=w.tolist(),B=B,
                         status=res.message,iterations=int(res.nit)))
        if j==steps:break
        # The gradient has a cusp at each occupied point. Use symmetric
        # slopes for the proposal, and accept only actual improvement.
        lam = -np.polyfit(z[idx],D[idx],1)[0]
        y = D+lam*z
        grad = .5*n*(y[idx+1]-y[idx-1])
        curvature = x*x*np.exp(-x)*s[idx]**2*w*n/np.gradient(idx)
        delta = np.clip(grad/curvature,-.28*np.gradient(idx)/n,.28*np.gradient(idx)/n)
        changed = False
        for a in [1.,.5,.25,.125,.0625]:
            test = idx-np.rint(a*n*delta).astype(int)
            if np.array_equal(idx,test) or np.min(np.diff(test))<=0:
                continue
            if test[0]>=n or test[-1]<=n or min(test)<=0 or max(test)>=2*n:
                continue
            row = np.array([np.ones(len(w)),z[test]-z[n]])
            wt = w+row.T@np.linalg.solve(row@row.T,[1.-sum(w),-row[1]@w])
            trial = objective(test,wt)[0]
            if min(wt)>0 and trial<B-1.e-14:
                idx,w = test,wt
                changed = True
                break
        if not changed:
            break
    return hist


def integer_weights(w):
    p = [round(a*W) for a in w]
    p[-1] += W-sum(p)
    assert min(p)>0
    return p


def main():
    data = []
    for x in [4.,.5]:
        for number in [2,3,4,5,6,7,8,10,12,16,20,24,32]:
            n = 1024
            idx,w = propose(x,number,n)
            try:
                hist = solve(x,n,idx,w)
            except Exception as e:
                print("failed",x,n,idx,w,e,flush=True)
                raise
            best = min(hist,key=lambda z:z["B"])
            print(x,number,len(hist),hist[0]["B"],best["B"],best["status"],flush=True)
            data.append(dict(x=str(F(x)),n=n,number=number,atoms=list(zip(
                best["nodes"],integer_weights(best["weights"]))),history=hist))
    (ROOT/"ring.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    main()
