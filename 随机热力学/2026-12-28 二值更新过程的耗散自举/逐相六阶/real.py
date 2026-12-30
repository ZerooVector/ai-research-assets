"""From rotated resistance graphs to actual finite-drive Markov generators.
Adapted from ../六阶极限/physical.py for unequal masses and general commuting involutions.
"""
from rotate import *
from bimodal import cost,logq


def realize(A,h,J,a0,delta,diagnose=False):
    a=it(a0)
    tau=it(delta)
    rt,x,V,Y=fields(h)
    d=[q*q for q in rt]
    n=len(x)
    A=add(scale(A,1-tau),unit(n),tau*tau)
    inv=inverse(A)
    direct=(3-dot(h[0],row(A,h[1])))/4
    assert direct.lo>0
    assert min(t.lo for v in h for t in row(A,v))>0
    verify(mm(A,J),mm(J,A))
    verify(mm(J,J),unit(n))
    score=metric(A,h,J)
    N=n+2
    m=[it(int(i in (0,2)))-a*sum(d0*t**i for t,d0 in zip(x,d)) for i in range(4)]
    den=m[0]*m[2]-m[1]**2
    s0=(m[0]*m[3]-m[1]*m[2])/den
    p0=(m[1]*m[3]-m[2]**2)/den
    delta=(s0*s0-4*p0).sqrt()
    lo=(s0-delta)/2
    hi=(s0+delta)/2
    p=[a*t for t in d]+[(m[0]*hi-m[1])/delta,(m[1]-lo*m[0])/delta]
    assert all(t.lo>0 for t in p)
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
    if diagnose:
        i,j=max(((i,j) for i in range(N) for j in range(i)),key=lambda ij:full[ij[0]][ij[1]].lo)
        return {"pair":[i,j],"off_diagonal":full[i][j].pair(32)}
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
    return dict(a=a0,interior=n,full_states=N+1,
                direct=direct.pair(),limit=score.pair(),gain=gain.pair(),cost=physical.pair(75),
                minimum_flow=min((flows[i][j] for i in idx for j in range(i)),key=lambda t:t.lo).pair(46),
                mu=vector(mu),alpha=vector(alpha),exitflow=vector(exitflow),
                S=matrix(M),fast_symmetry=matrix(J),recurrences=N)

PLAN={"single":((0,1,-1),2000,".02"),"series":((0,1,1),5000,".02"),
      "twins":((0,2,-1),1000,".04"),"equal":((2,3,-1),1000,".04"),
      "cycle":((2,3,-1),1000,".04"),"sparse":((1,2,1),1000,".04")}


def pair(name,drives=("1e-3","1e-5","1e-7","1e-9")):
    data,A,h,J=graph(name)
    label,lam,s=PLAN[name]
    info,r,tests=coef(data,A,h,J)
    t=next(z for z in tests if z[0]==label)
    M,H,V,T=extension(A,h,J,t,r,it(".01"),it(lam),it(s))
    U=metric(A,h,J)
    assert T.lo>U.hi
    ans={"case":name,"trial":label,"Lambda":lam,"eta":"1/100","s":s,
         "A":matrix(M),"h":matrix(H),"J":matrix(V),
         "before":U.pair(32),"after":T.pair(32),"gain_in_T":(T-U).pair(30),
         "physical":[]}
    for a in drives:
        delta={"1e-3":".1","1e-5":".01"}.get(a,".001") if name=="series" else ".001"
        old=realize(A,h,J,a,delta);new=realize(M,H,V,a,delta)
        dv=it(old["gain"][1]);dt=it(new["gain"][0])
        assert dt.lo>dv.hi and Q(new["cost"][1])<Q(old["cost"][0])
        lo,hi=Q(new["gain"][0])-Q(old["gain"][1]),Q(new["gain"][1])-Q(old["gain"][0])
        ans["physical"].append({"a":a,"delta":delta,"old":old,"new":new,
                "extra_saving_per_a6":[it(lo).pair(24)[0],it(hi).pair(24)[1]]})
        print(name,a,it(lo).pair(15),flush=True)
    return ans


if __name__=="__main__":
    emit("real.json",[pair(name) for name in CASES])
