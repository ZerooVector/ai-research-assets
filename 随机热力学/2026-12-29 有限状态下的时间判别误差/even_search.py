"""Floating-point candidate search only. Does not enter an upper certificate."""
import json
import itertools as it
import numpy as np
from scipy.optimize import minimize,LinearConstraint
from arith import ROOT


def orientations():
    # Labels 0:3 have out-degree three, the others two.
    pairs = list(it.combinations(range(6),2))
    relabel = [p+q for p in it.permutations(range(3)) for q in it.permutations(range(3,6))]
    done = set()
    for mask in it.product((0,1), repeat=15):
        edges = tuple(e[::1-2*t] for e,t in zip(pairs,mask))
        degrees = [0]*6
        for i,_ in edges:
            degrees[i] += 1
        if degrees!=[3]*3+[2]*3 or frozenset(edges) in done:
            continue
        for p in relabel:
            done.add(frozenset((p[i],p[j]) for i,j in edges))
            q = p[3:]+p[:3]
            done.add(frozenset((q[j],q[i]) for i,j in edges))
        yield edges


def matrices(edges):
    n = max(max(e) for e in edges)+1
    N = len(edges)
    E = np.eye(N)
    a,b = np.array(edges).T
    incidence = np.eye(n)[a].T - np.eye(n)[b].T
    lists = np.vstack((np.eye(n)[a].T,np.eye(n)[b].T))
    mat = np.vstack((np.ones((1,N)),incidence[1:]))
    p0 = np.linalg.lstsq(mat,np.eye(n)[0],rcond=None)[0]
    kernel = np.linalg.svd(mat,full_matrices=True)[2][n:].T
    return E,lists,mat,p0,kernel


def optimize(edges,starts,rng):
    E,L,M,w0,K = matrices(edges)
    assert w0.min()>1e-8
    k = K.shape[1]
    eq = LinearConstraint(K,1e-8-w0,np.inf)
    rows,cols = np.nonzero(L)
    Tr = np.zeros((len(cols),len(cols)))
    Tr[rows[:,None]==rows[None,:]]=1.
    idx = np.arange(len(cols))
    def make(y):
        o = np.sign(y[cols,None]-y[None,cols])*Tr
        D = o @ E[cols]
        def calc(u):
            w = w0+K@u
            P = L@w
            x = (D@w)/P[rows]
            r = E[cols].T@x
            val = w@r**2
            lam = (w*r)[cols]/P[rows]
            grad = r*r+2*(lam@D-(lam*x)@L[rows])
            return -0.75*val, -0.75*grad@K
        return calc
    sols=[]
    for _ in range(starts):
        y = rng.normal(size=len(E))
        u = np.zeros(k)
        for i in range(10):
            res = minimize(make(y), u, method="SLSQP", jac=True,
                           constraints=[eq], options={"ftol":1e-13,"maxiter":125})
            u = res.x
            w = w0+K@u
            r = (np.sign(y[cols,None]-y[None,cols])*Tr) @ w[cols]
            z = E[cols].T@(r/(L@w)[rows])
            change = np.sign(z[cols,None]-z[None,cols])-np.sign(y[cols,None]-y[None,cols])
            y = z
            if not np.any(change*Tr):
                break
        sols.append((-res.fun,w,y,bool(res.success),i+1))
    best = max(sols,key=lambda pair:pair[0])
    return dict(edges=edges,score=float(best[0]),w=best[1].tolist(),r=best[2].tolist(),
                success=best[3],iterations=best[4],
                searches=len(sols),max_balance_error=float(np.max(abs(M@best[1]-np.eye(len(M))[0]))),
                all_sorted_scores=sorted([float(a) for a,*_ in sols],reverse=True))


if __name__=="__main__":
    rng = np.random.default_rng(87213)
    studies = []
    for edges in orientations():
        row = optimize(edges,400,rng)
        print(row["score"],row["success"],row["searches"],flush=True)
        studies.append(row)
    (ROOT/"even_search.json").write_text(json.dumps(studies,indent=2)+"\n", encoding="utf8", newline="\n")
