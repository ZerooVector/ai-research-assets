"""Independent exact identities, graph tests, a failed shortcut and a coarse-grid check."""
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import sys
import json
from poly import X,P,certificate
from proof import dec,shift
ROOT=Path(__file__).resolve().parent


def solve(A,b):
    R=[r[:]+[t] for r,t in zip(A,b)]
    for i in range(len(R)):
        assert R[i][i]>0
        R[i]=[v/R[i][i] for v in R[i]]
        for j in range(len(R)):
            if j!=i:
                R[j]=[a-R[j][i]*z for a,z in zip(R[j],R[i])]
    return [r[-1] for r in R]


def build():
    # Parallel paths with cross edges, a short circuit between equipotentials and a direct edge.
    paths=[(Q(7,10),[0,1,2,3,4,9]),(Q(2,5),[0,5,6,7,8,9]),
           (Q(1,5),[0,1,6,4,9]),(Q(1,5),[0,9])]
    x=list(map(Q,[-1,'-.83','-.37',0,'.69','-.56','-.37','.14','.86',1]))
    currents=[Q(0)]*len(x)
    edges=[(2,6,Q(901))]
    for load,path in paths:
        for i,j in zip(path,path[1:]):
            edges.append((i,j,load/(x[j]-x[i])))
    H=[[Q(0)]*len(x) for _ in x]
    for i,j,c in edges:
        assert c>0
        H[i][i]+=c;H[j][j]+=c
        H[i][j]-=c;H[j][i]-=c
        currents[i]+=c*(x[i]-x[j])
        currents[j]+=c*(x[j]-x[i])
    assert currents==[Q(-3,2)]+[0]*8+[Q(3,2)]
    return x[1:-1],[r[1:-1] for r in H[1:-1]],edges


def graph(cand):
    x,H,edges=build()
    n=len(x)
    Pn,Qd,tst,t=certificate(cand)
    g,h,k,b,d,c,r,eta=[t[key] for key in ["g","h","k","b","d","c","r","eta"]]
    f,p,T1,T2,s,m,ell,D=[t[key] for key in ["f","q","T1","T2","s","m","ell","D"]]
    # Check residues and polynomial equations independently.
    assert t["S"].val(-1)==t["S"].val(1)==0
    assert (h*t["S"].dx().dx()-g*T1*t["F"].dx().dx()-k*T2*t["G"].dx().dx()).a==[0]
    for l in [Q(1,1000),Q(1),Q(7),b,d,c,Q(1000000)]:
        w=r*l*(l+c)/((l+b)*(l+d))
        assert w==r-g/(l+b)+h/(l+d)
        assert 1/w==1/r+9*eta/l-k/(l+c)
    def E(v):
        vv=[0]+v+[0]
        return sum(a*(vv[i]-vv[j])**2 for i,j,a in edges)
    U=[1-y*y for y in x]
    Y=[v*y for v,y in zip(U,x)]
    for i in range(n):
        Xv=x[i];u=U[i]
        w=t["M"].val(Xv)/D.val(Xv)
        for a in [Q(-11,9),Q(0),Q(3,11)]:
            F=u*f.val(Xv)+T1.val(Xv)*a
            G=u*p.val(Xv)+T2.val(Xv)*a
            S=u*s.val(Xv)+a
            val=u*u*(r+Xv**2/r)-6*u*w-g*(2*u*F-b*F*F)-k*(2*u*Xv*G-c*G*G)+h*(2*u*S-d*S*S)
            expected=-u*u*t["slack"].val(Xv)**2-D.val(Xv)*(a-u*ell.val(Xv)/D.val(Xv))**2
            assert val==expected and val<=0
    # Matrix of discrete contraction, positive definite by exact elimination.
    L=[[H[i][j]*(h-g*T1.val(x[i])*T1.val(x[j])-k*T2.val(x[i])*T2.val(x[j]))
        for j in range(n)] for i in range(n)]
    solve(L,[Q(1)]*n)
    # Compare the exact right side of (1) to (3) on three scales.
    values=[]
    for scale in [Q(1,50),Q(1),Q(90)]:
        mass=[scale*Q(3+(i*7)%13,24) for i in range(n)]
        def resolvent(v,lam):
            src=[w*a for w,a in zip(mass,v)]
            R=[r[:] for r in H]
            for i in range(n):
                R[i][i]+=lam*mass[i]
            sol=solve(R,src)
            obj=sum(s*a for s,a in zip(src,sol))
            assert obj==E(sol)+lam*sum(w*a*a for w,a in zip(mass,sol))
            return obj,sol
        b0,phi=resolvent(Y,0)
        bd,psi=resolvent(U,d)
        aa=sum(w*u*u*(r+y*y/r) for w,u,y in zip(mass,U,x))
        raw=aa-9*resolvent(U,0)[0]+9*eta*b0-g*resolvent(U,b)[0]+h*bd-k*resolvent(Y,c)[0]
        W=[t["M"].val(y)/D.val(y)+3*eta*y*v for y,v in zip(x,phi)]
        F=[t["F"].val(y)+T1.val(y)*(a-t["S"].val(y)) for y,a in zip(x,psi)]
        G=[t["G"].val(y)+T2.val(y)*(a-t["S"].val(y)) for y,a in zip(x,psi)]
        trial=E(W)-9*eta*E(phi)+g*E(F)+k*E(G)-h*E(psi)
        assert raw<=trial<=Q("0.05328")*729/256
        values.append(dict(scale=str(scale),slack_lower=dec(trial-raw,12)))
    return dict(n=cand["n"],nodes=n+2,edges_counting_parallel=len(edges),
                zero_drop_conductance=901,local_identities=3*n,
                discrete_pivots=n,samples=values)


def checks(samples):
    for n in [1,2,7,19,64]:
        a=[(i+2)*(-3)**i for i in range(n+1)]
        for s in [-1,1]:
            b=shift(a,s,n+4)
            assert b==[sum((a[i]<<(n+4-i))*comb(i,j)*s**(i-j) for i in range(j,n+1))
                       for j in range(n+1)]
    # A pointwise contraction can have a norm larger than 1.
    # t=1-2x^2 scaled by 9/10, y=1-x^2.
    T=Q(9,10)*(1-2*X**2)
    Y=1-X**2
    def eng(a):
        p=(a.dx()**2).prim()
        return p.val(1)-p.val(-1)
    ratio=eng(T*Y)/eng(Y)
    assert ratio>1
    # The naive midpoint approximation is below the independently feasible chain.
    N=100
    p,q,*_=certificate(samples[0])
    approx=sum(p.val(Q(2*i+1,2*N))/q.val(Q(2*i+1,2*N)) for i in range(N))*Q(768,729*N)
    assert approx<Q("0.05323999381514")
    return dict(shift_examples=10,energy_ratio=str(ratio),midpoint_100=dec(approx,16),
                graph=[graph(a) for a in samples])


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("use --write or no arguments")
    data=checks(json.loads((ROOT/"trials.json").read_bytes()))
    path=ROOT/"cross.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(path.read_bytes())
    print(data["energy_ratio"],data["midpoint_100"],len(data["graph"]))
