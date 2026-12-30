"""Reconstruct full Markov chains from repeated fast eigenvalues, in integer intervals."""
import sys
import json
from pathlib import Path
from fractions import Fraction as Q

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"临界六阶"))
from bimodal import it, zero, logq, cost
K=it(512)/729
L=it(256)/81


def tr(A):
    return [list(x) for x in zip(*A,strict=True)]


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def row(A,x):
    return [dot(q,x) for q in A]


def outer(x,y):
    return [[u*v for v in y] for u in x]


def unit(n):
    return [[it(int(i==j)) for j in range(n)] for i in range(n)]


def mm(A,B):
    return [[dot(q,r) for r in tr(B)] for q in A]


def add(A,B,c=1):
    return [[u+c*v for u,v in zip(a,b,strict=True)] for a,b in zip(A,B,strict=True)]


def scale(A,c):
    return [[v*c for v in r] for r in A]


def verify(A,B,n=68):
    for r in add(A,B,-1):
        for v in r:
            zero(v,n)


def verifyv(x,y,n=68):
    verify([x],[y],n)


def normalize(x):
    m=dot(x,x).sqrt()
    return [v/m for v in x]


def vector(x):
    return [v.pair(32) for v in x]


def matrix(A):
    return [vector(q) for q in A]


def normsq(x):
    return dot(x,x)


def design(xs,d,lam,eta,sign=1):
    # H=d*(lambda I - eta 11'), including a case with all internal edges absent.
    n=len(xs)
    x=list(map(it,xs))
    d=it(d)
    V=[d.sqrt()*(1-u*u) for u in x]
    Y=[u*v for u,v in zip(x,V)]
    J=unit(n)
    inv=scale(J,it(1)/lam)
    R=outer([it(1)]*n,[it(1)]*n)
    A=add(scale(J,lam),R,-eta)
    g=add(scale(J,lam*d),R,-eta*d)
    projections=[J]
    if eta:
        P=scale(R,it(1)/n)
        inv=add(inv,P,it(1)/(lam-n*eta)-it(1)/lam)
        projections=[P,add(J,P,-1)]
    verify(mm(inv,A),unit(n))
    left=row(g,[1-u for u in x])
    right=row(g,[1+u for u in x])
    direct=it(3)/4-dot([1-u for u in x],right)/4
    assert min(t.lo for t in left+right+[direct])>0
    val=it(0)
    for P in projections:
        u,v=row(P,V),row(P,Y)
        val+=(normsq(u)*normsq(v)).sqrt()
        a,b=normalize(u),normalize(v)
        drift=[p-q for p,q in zip(a,b)]
        div=normsq(drift)
        # Exact Cauchy equality test on the rational data (the factor sqrt(d) cancels).
        xs0=list(map(Q,xs))
        v0=[1-t*t for t in xs0]
        y0=[t*r for t,r in zip(xs0,v0)]
        def project(r):
            if len(projections)==1:
                return r
            mean=sum(r)/n
            return [mean]*n if P is projections[0] else [t-mean for t in r]
        l0,r0=project(v0),project(y0)
        lhs=dot(l0,r0)
        if lhs>0 and lhs**2==normsq(l0)*normsq(r0):
            zero(div)
        else:
            assert div.lo>0
            J=add(J,outer(drift,drift),-2/div)
    verify(mm(J,J),unit(n))
    verify(mm(J,A),mm(A,J))
    zero(val-dot(row(J,V),Y))
    J=scale(J,sign)
    score=K*sign*val-L*dot(V,row(inv,V))
    return A,inv,J,x,d,score,direct


def realize(xs,d0,lam,eta,a0,sign=1):
    a=it(a0)
    A,inv,J,x,d,score,direct=design(xs,d0,lam,eta,sign)
    n=len(x)
    N=n+2
    m=[it(int(i in (0,2)))-a*d*sum(t**i for t in x) for i in range(4)]
    den=m[0]*m[2]-m[1]**2
    s0=(m[0]*m[3]-m[1]*m[2])/den
    p0=(m[1]*m[3]-m[2]**2)/den
    delta=(s0*s0-4*p0).sqrt()
    lo=(s0-delta)/2
    hi=(s0+delta)/2
    p=[a*d]*n+[(m[0]*hi-m[1])/delta,(m[1]-lo*m[0])/delta]
    xx=x+[lo,hi]
    for j in range(4):
        zero(dot(p,[z**j for z in xx])-int(j in (0,2)))
    g=(9-4*a*a).sqrt()
    s=2*a/(3+g)
    z=1-s*s
    w=1+a*s
    root=[q.sqrt() for q in p]
    v=[u*r for u,r in zip(xx,root)]
    B=tr([root,v])
    C=add(unit(N),mm(B,tr(B)),-1)
    E=[r[:n] for r in unit(N)]
    T=mm(C,E)
    # Inverse square root from the small matrix by binomial series with a norm tail.
    Z=add(unit(n),mm(tr(T),T),-1)
    assert max(sum(max(abs(t.lo),abs(t.hi)) for t in r) for r in Z)<it("0.01").lo
    F=unit(n)
    term=unit(n)
    for j in range(1,63):
        term=scale(mm(term,Z),it(2*j-1)/(2*j))
        F=add(F,term)
    tail=it("1e-125")
    assert Q(1,100)**63*100/99<Q("1e-125")
    for r in F:
        for i,t in enumerate(r):
            r[i]=type(t)(t.lo-tail.hi,t.hi+tail.hi)
    W=mm(T,F)
    verify(mm(tr(W),W),unit(n))
    verify(mm(tr(B),W),[[it(0)]*n]*2)
    full=add(scale(outer(v,v),g),mm(mm(W,A),tr(W)),1/a)
    verify(mm(full,W),scale(mm(W,A),1/a))
    verifyv(row(full,v),[g*t for t in v])
    verifyv(row(full,root),[it(0)]*N)
    assert min(-full[i][j].hi for i in range(N) for j in range(N) if i!=j)>0
    idx=range(N)
    U=[y*(t*t-1) for y,t in zip(root,xx)]
    def fast(h):
        vec=row(tr(W),U)
        P=scale(add(unit(n),J,h),it(1)/2)
        f=row(W,row(inv,row(P,vec)))
        return [1-h*s*t+a**3*it(16)/9*q/y for t,q,y in zip(xx,f,root)]
    b,c=fast(1),fast(-1)
    def apply(t):
        q=[x*y for x,y in zip(t,root)]
        return [w*t[i]+d0/root[i] for i,d0 in enumerate(row(full,q))]
    Ab,Ac=apply(b),apply(c)
    assert min(t.lo for t in b+c+Ab+Ac)>0
    mu=[p[i]*b[i]*c[i]/z for i in idx]
    alpha=[p[i]*b[i]*Ac[i]/z for i in idx]
    exitflow=[p[i]*c[i]*Ab[i]/z for i in idx]
    for t in [mu,alpha,exitflow]:
        zero(sum(t)-1)
    M=[[-full[i][j]*root[j]*b[j]/(root[i]*b[i])-int(i==j)*w for j in idx] for i in idx]
    flows=[[mu[i]*M[i][j] for j in idx] for i in idx]
    verifyv(row(M,[it(1)]*N),[-q/t for q,t in zip(exitflow,mu)])
    verifyv(row(tr(M),mu),[-t for t in alpha])
    assert min(flows[i][j].lo for i in idx for j in idx if i!=j)>0
    # Independent order-N recurrence check of the measured law.
    seq=[]
    f=[it(1)]*N
    for j in range(N+2):
        seq.append(dot(mu,f))
        f=row(M,f)
    zero(seq[0]-1)
    zero(seq[1]+1)
    for j in idx:
        zero(seq[j+2]+5*seq[j+1]+(4+a*a)*seq[j],30)
    physical=sum(cost(alpha[i],exitflow[i]) for i in idx)
    physical+=sum(cost(flows[i][j],flows[j][i]) for i in idx for j in range(i))
    local=sum((alpha[i]-exitflow[i])*logq(Ac[i]/Ab[i]) for i in idx)
    zero(physical-local)
    F2=2*a*logq((1+a)/(1-a))+a*logq((3+2*a)/(3-2*a))
    gain=(F2-physical)/a**6
    return dict(a=a0,sign=sign,interior=n,full_states=N+1,root=lam,rank_one=eta,
                direct=direct.pair(),limit=score.pair(),gain=gain.pair(),cost=physical.pair(45),
                minimum_flow=min((flows[i][j] for i in idx for j in range(i)),key=lambda t:t.lo).pair(38),
                mu=vector(mu),alpha=vector(alpha),exitflow=vector(exitflow),
                S=matrix(M),fast_symmetry=matrix(J),recurrences=N)

MODELS=[(["-.6",".6"],".14",15,0),(["-.65","-.25",".6"],".0625",21,1),
        (["-.4",".6","-.4",".6"],".05",15,1),(["-.4","-.42",".4",".46",".05"],".035",16,1),
        (["-.85",".55",".75"],".03125",42,1),(["-.84",".7","-.84",".7"],".025",40,1),
        (["-.8","-.82",".9",".76",".65"],".02",48,1)]


def run():
    out=[]
    for label,model in enumerate(MODELS):
        rows=[]
        for a in ["1e-3","1e-5","1e-7","1e-9"]:
            r=realize(*model,a)
            print(r["interior"],a,r["gain"],r["limit"][0],flush=True)
            rows.append(r)
        rows.append(realize(*model,"1e-5",-1))
        assert Q(rows[-1]["gain"][1])<0
        improved=label not in (1,2,3)
        for entry in rows[:-1]:
            for key in ["limit","gain"]:
                if improved:
                    assert Q(entry[key][0])>0
                else:
                    assert Q(entry[key][1])<0
        assert abs(Q(rows[-2]["limit"][0])-Q(rows[-2]["gain"][1]))<Q("1e-7")
        out.append({"parameters":list(model),"improved":improved,"chains":rows})
    return out


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Run without -O or extra arguments.")
    obj=run()
    p=ROOT/"physical.json"
    if sys.argv[1:]:
        p.write_text(json.dumps(obj,indent=1)+"\n",encoding="utf8",newline="\n")
    assert json.loads(p.read_bytes())==obj
