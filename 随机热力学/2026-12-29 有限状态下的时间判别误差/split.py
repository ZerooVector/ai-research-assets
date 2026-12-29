"""A state-splitting experiment. True forward paths, exact budget repair.
F denotes Fraction. All displayed brackets include omitted Poisson mass,
roundoff of nonnegative probabilities and all unresolved likelihood signs.
"""
from arith import F, S, shown, exp_range, emit
from collections import defaultdict
from functools import cache
from math import factorial


X=F(1,2)
CUT=17
Z=10**36


def sign(x):
    return int(x>0)-int(x<0)


@cache
def log3range(r):
    # 1 <= r <= 5. Fixed point interval on 2*atanh((r-1)/(r+1)).
    assert 1<=r<=5
    t=(r-1)/(r+1)
    l=(Z*t)//1
    u=l+1
    a,b=l,u
    L=H=0
    for k in range(92):
        L+=2*a//(2*k+1)
        H+=2*b//(2*k+1)+1
        a=a*l*l//(Z*Z)
        b=b*u*u//(Z*Z)+1
    H+=4*b
    return F(L,Z),F(H,Z)


def entropy(edges):
    # entries (from,to,F+,F-,old sign)
    A=B=0
    for i,j,p,q,_ in edges:
        hi,lo=max(p,q),min(p,q)
        a,b=log3range(hi/lo)
        A+=(hi-lo)*a
        B+=(hi-lo)*b
    return A,B


def mix(edges,z):
    return [(i,j,p-z*(p-q)/2,q+z*(p-q)/2,h) for i,j,p,q,h in edges]


def repair(edges,A,B):
    l,r=F(0),F(1)
    assert entropy(edges)[0]>B
    for k in range(84):
        z=(l+r)/2
        a,b=entropy(mix(edges,z))
        if a>B:
            l=z
        elif b<A:
            r=z
        else:
            break
    assert r-l<F(1,10**21)
    assert entropy(mix(edges,l))[0]>B and entropy(mix(edges,r))[1]<A
    return l,r


def model(leaf):
    p=F(3,32) if leaf else F(1,8)
    out=[(i,(i+1)%3,p,p/3,1) for i in range(3)]
    if leaf:
        out.append((3,0,F(1,16),F(1,16),0))
    return out


def split(base,leaf,d):
    w=3 if leaf else 2
    other=4 if leaf else 3
    inc={(0,1),(1,other),(other,w),(w,0)}
    out=[]
    for i,j,p,q,mark in base:
        if i*j:
            out.append((i,j,p,q,mark))
        else:
            for node in (0,other):
                l,r=i or node,j or node
                delta=d*(int((l,r) in inc)-int((r,l) in inc))
                out.append((l,r,p/2+delta,q/2-delta,mark))
    special=[3,0,1,other,3] if leaf else [0,1,other]
    return out,special


def stationary(edges):
    # stationary masses for equal exit X.
    n=1+max(max(i,j) for i,j,*_ in edges)
    p=[F(0)]*n
    q=[F(0)]*n
    for i,j,l,r,_ in edges:
        assert l>0 and r>0 and i!=j
        p[i]+=l
        q[i]+=r
        p[j]+=r
        q[j]+=l
    assert min(p)>0 and p==q and sum(p)==X
    return [m/X for m in p]


def word(edges,path):
    # Probability of exactly this word at time 1, relative to exp(-X).
    pi=stationary(edges)
    weight={(u,v):a for i,j,p,q,_ in edges for u,v,a in [(i,j,p),(j,i,q)]}
    value=pi[path[0]]/factorial(len(path)-1)
    for i,j in zip(path,path[1:]):
        value*=weight[i,j]/pi[i]
    return value


def scaled(prob):
    a,b=exp_range(-X)
    return prob*a/S,prob*b/S


def observed(edges,l=F(0),r=F(0)):
    # Label by log affinity up to sign. The old (coarse) statistic counts
    # oriented triangle steps, the new one uses all nonzero log ratios.
    pi=stationary(edges)
    left,right=mix(edges,l),mix(edges,r)
    assert stationary(left)==stationary(right)==pi
    adj=[[] for _ in pi]
    keys={}
    logs=[]
    for (i,j,p,q,h),(_,_,P,Q,_) in zip(left,right):
        s=sign(p-q)
        if s==0:
            z=-1
        else:
            ratios=max(p/q,q/p),max(P/Q,Q/P)
            if ratios not in keys:
                keys[ratios]=len(keys)
                logs.append((int(Z*log3range(ratios[1])[0]),int(Z*log3range(ratios[0])[1])))
            z=keys[ratios]
        adj[i].append((j,min(p,P)*S//pi[i],z,s,h))
        adj[j].append((i,min(q,Q)*S//pi[j],z,-s,-h))
    assert all(sum(a[1] for a in row)<=S*X for row in adj)
    M=len(logs)
    zero=(0,)*(1+M)
    counts={(i,zero):int(exp_range(-X)[0]*v) for i,v in enumerate(pi)}
    tot=bad=tie=amb=old=0
    cache_sign={}
    for n in range(CUT+1):
        nxt=defaultdict(int)
        for (i,c),value in counts.items():
            tot+=value
            old+=value*sign(c[0])
            if c not in cache_sign:
                a=sum(k*pair[k<0] for k,pair in zip(c[1:],logs))
                b=sum(k*pair[k>=0] for k,pair in zip(c[1:],logs))
                assert a<=b
                cache_sign[c]=-1 if b<0 else 1 if a>0 else 0 if a==b==0 else 2
            mode=cache_sign[c]
            if mode==-1:
                bad+=value
            elif mode==0:
                tie+=value
            elif mode==2:
                amb+=value
            if n<CUT:
                for j,rate,z,s,h in adj[i]:
                    y=list(c)
                    y[0]+=h
                    if s:
                        y[z+1]+=s
                    nxt[j,tuple(y)]+=value*rate
        counts={k:v//(S*(n+1)) for k,v in nxt.items() if v>=S*(n+1)}
    loss=S-tot
    assert 0<=loss<S//10**18
    a=F(2*bad+tie,2*S)
    b=a+F(amb+loss,S)
    assert 0<=a<=b<=F(1,2)
    return (a,b),(F(old-loss,S),F(old+loss,S)),(loss,amb,bad,tie)


def difference(base,smaller):
    return base[0]-smaller[1],base[1]-smaller[0]


def show(pair):
    return shown(*pair,19)


def run(leaf):
    base=model(leaf)
    A,B=entropy(base)
    base_err,old0,_=observed(base)
    split0,path=split(base,leaf,F(0))
    W=word(split0,path)
    assert W==word(split0,path[::-1])
    p0=stationary(base)
    ps=stationary(split0)
    assert ps==[p0[0]/2]+p0[1:]+[p0[0]/2]
    assert 4*W==word(base,[i if i<len(p0) else 0 for i in path])
    trial=[]
    for power in (10,14,20,32):
        d=F(1,2**power)
        edges,alt=split(base,leaf,d)
        assert stationary(edges)==ps and alt==path
        l,r=repair(edges,A,B)
        E1,E2=entropy(edges)
        K=512*X**3/min(p for e in base for p in e[2:4])**4
        assert 0<E1-B<E2-A<K*d*d and r<=(E2-A)/A
        pre=scaled(word(edges,path)-word(edges,path[::-1]))
        assert pre[0]>=2*scaled(4*W)[1]*d/X
        err,old,record=observed(edges,l,r)
        before,coarse,_=observed(edges)
        slope=4*X*d*d/min(p for e in base for p in e[2:4])**2
        assert max(map(abs,difference(old0,coarse)))<=2*slope
        assert max(map(abs,difference(coarse,old)))<=2*X*r
        # Products of positive factors, enclosing the repaired special pair.
        L,R=mix(edges,l),mix(edges,r)
        low=[(i,j,min(p,P),min(q,Q),h) for (i,j,p,q,h),(_,_,P,Q,_) in zip(L,R)]
        high=[(i,j,max(p,P),max(q,Q),h) for (i,j,p,q,h),(_,_,P,Q,_) in zip(L,R)]
        def raw(m,path):
            rates={(u,v):a/ps[u] for i,j,p,q,_ in m for u,v,a in [(i,j,p),(j,i,q)]}
            value=ps[path[0]]/factorial(len(path)-1)
            for i,j in zip(path,path[1:]):
                value*=rates[i,j]
            return value
        cheap=(scaled(raw(low,path)-raw(high,path[::-1]))[0],
               scaled(raw(high,path)-raw(low,path[::-1]))[1])
        assisted=((1-old[1]-cheap[1])/2,(1-old[0]-cheap[0])/2)
        simplegain=difference(base_err,assisted)
        gain=difference(base_err,err)
        assert gain[0]>0 and err[1]<assisted[0] and cheap[0]>0
        if power==32:
            assert simplegain[0]>0
        trial.append(dict(delta=d,bias_edges=edges,lambda_bracket=[l,r],
                          entropy_excess=show((E1-B,E2-A)),pre_repair_error=show(before),
                          parent_rule_V=show(old),extra_V_from_word=show(cheap),
                          selected_gain=show(simplegain),new_error=show(err),
                          optimal_rule_gain=show(gain),counting_units=record))
    return dict(leaf=leaf,parent_edges=base,stationary=ps,Sigma=show((A,B)),
                parent_error=show(base_err),word=path,word_mass_prior=show(scaled(4*W)),
                trials=trial)


if __name__=="__main__":
    report=dict(x=X,cut=CUT,units=S,log_units=Z,
                counting_order=["lost","unknown_sign","negative","ties"],
                cases=[run(False),run(True)])
    emit("split.json",report)
