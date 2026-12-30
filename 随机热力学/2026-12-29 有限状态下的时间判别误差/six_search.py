"""Numerical ranking search for rational test points. Optional and independent of proof."""
import itertools as it
import json
from scipy.optimize import LinearConstraint,minimize
from arith import ROOT
import numpy as np
from even_search import orientations,matrices

def base(edges):
    E,L,M,w0,K=matrices(edges)
    def cubic(x):
        w=w0+K@x
        q=L*w/(L@w)[:,None]
        ms=(q**3).sum(axis=1)
        grad=1.5*np.sum(q*q,axis=0)-ms@L
        return .5*((L@w)@ms),grad@K
    res=minimize(cubic,K.T@w0,jac=True,tol=1e-12)
    w=w0+K@res.x
    p=L@w
    q=L*w/p[:,None]
    return E,L,M,w,K,res.fun,q

def lists(L):
    arrays=[]
    for i,mask in enumerate(L):
        a=mask.nonzero()[0].tolist()
        x=list(it.permutations(a))
        if i==3: x=x[:1]
        arrays.append(np.array(x))
    return arrays

def mid(x,q):
    z=q[x]
    m=0.5*z+np.cumsum(z,axis=1)-z
    r=np.zeros((len(x),len(q)))
    r[np.arange(len(x))[:,None],x]=m
    return r

def half(l,q):
    mat=np.array(list(it.product(*(range(len(a))for a in l))),dtype=int)
    return mat, sum(mid(a,b)[c] for a,b,c in zip(l,q,mat.T))

def lowsets(edges,threshold):
    E,L,M,w,K,F,q=base(edges)
    l=lists(L)
    A,U=half(l[:6],q[:6])
    B,V=half(l[6:],q[6:])
    h=[]
    for start in range(0,len(A),24):
        diff=U[start:start+24,None,:]-V[None,:,:]
        sel=np.where(3*(diff*diff)@w<threshold)
        h.append(np.c_[A[start+sel[0]],B[sel[1]]])
    return np.vstack(h)

def Dbank(L,l):
    result=[]
    for r in range(12):
        b=[]
        for a in l[r]:
            m=np.zeros((15,15))
            m[a[:,None],a[None,:]]=np.sign(np.arange(len(a))[:,None]-np.arange(len(a))[None,:])
            b.append(m)
        result.append(b)
    return result

def score(edges,sbook=None):
    E,L,M,w,K,F,q=base(edges)
    l=lists(L)
    db=Dbank(L,l)
    ids=np.argmax(L[:6],axis=0)
    idt=np.argmax(L[6:],axis=0)+6
    trans=np.vstack([E,E])
    b=np.vstack((L[ids],L[idt]))
    for idx in (lowsets(edges,.07) if sbook is None else sbook):
        d=np.vstack([sum(db[i][j] for i,j in enumerate(idx) if i//6==h)for h in range(2)])
        def calc(u):
            t=w+K@u
            p=b@t
            a=d@t/p
            r=a[:15]+a[15:]
            lm=trans@(t*r)/p
            grad=r*r+2*(lm@d-(lm*a)@b)
            return -.75*t@r**2,-.75*grad@K
        res=minimize(calc,np.zeros(9),jac=True,method="SLSQP",
                     constraints=[LinearConstraint(K,1e-6-w,np.inf)],options={"ftol":1e-14,"maxiter":50})
        yield -res.fun,idx,w+K@res.x,res.status




def candidate(edges):
    E,L,M,w,K,F,q = base(edges)
    low = lowsets(edges,.07)
    study = sorted(score(edges,low),key=lambda z:-z[0])
    rows = [dict(score=float(v),order="".join(map(str,ids)),status=int(status))
            for v,ids,u,status in study]
    for i in range(min(2,len(study))):
        rows[i]["candidate"] = [round(x*10**11) for x in study[i][2]]
    return dict(edges=edges,cubic_search=F,center=[round(x*10**11) for x in w],rows=rows)


if __name__=="__main__":
    data = []
    for i,edges in enumerate(orientations()):
        if i<2:
            row = candidate(edges)
            print(i,row["rows"][0],flush=True)
        else:
            E,L,M,w,K,F,q = base(edges)
            row = dict(edges=edges,cubic_search=F,center=[round(x*10**11) for x in w])
        data.append(row)
    (ROOT/"six_search.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
