"""Enumerate endpoint supports and check algebra on non-lumpable rational networks."""
from itertools import combinations, product
from verify import F, col, diag, mm, mv, trans, prod, inv, emit, verify
from resonance import construct, defect
from examples import d, a, b


def all_partitions(n):
    if n == 0:
        return [()]
    return [p+(v,) for p in all_partitions(n-1) for v in range(2+max(p,default=-1))]


def refines(p,q):
    return all(q[i]==q[j] for i,j in combinations(range(len(p)),2) if p[i]==p[j])


def pieces(p,ss):
    return frozenset(p[i] for i in ss)


def possible(n):
    """Only necessary support conditions, without assuming an ordering of the endpoints."""
    nodes = range(n)
    ss = [frozenset(g) for k in range(1,n) for g in combinations(nodes,k)]
    parts = all_partitions(n)
    cases = 0
    graphs = 0
    orientations = {}
    for p,q,r in product(parts,repeat=3):
        if not (n>len(set(p))>len(set(q))>len(set(r)) and refines(p,q) and refines(q,r)):
            continue
        def options(t,old):
            return [(i,j) for i in ss for j in ss if i.isdisjoint(j) and pieces(t,i)==pieces(t,j)
                    and pieces(old,i).isdisjoint(pieces(old,j))]
        choices = [options(p,tuple(nodes)),options(q,p),options(r,q)]
        # Two G0 singletons cannot carry the second interval on their own.
        choices[1] = [(i,j) for i,j in choices[1]
                      if any(p.count(p[k])>=2 for k in i|j)]
        if not all(choices):
            continue
        graphs += 1
        for pairs in product(*choices):
            A,D = (frozenset.union(*(t[h] for t in pairs)) for h in range(2))
            if A & D or not pieces(p,pairs[1][0]|pairs[2][0]).isdisjoint(
                    pieces(p,pairs[1][1]|pairs[2][1])):
                continue
            assert n == 4 and A|D == set(nodes)
            assert all(len(i)==len(j)==1 for i,j in pairs)
            seen = set()
            key = ""
            for k,(i,j) in enumerate(pairs):
                if k:
                    assert len((i|j)-seen)==1
                    assert (i==pairs[k-1][0]) != (j==pairs[k-1][1])
                    key += "A" if i-seen else "D"
                seen |= i|j
            cases += 1
            orientations[key] = orientations.get(key,0)+1
    return dict(n=n,partitions=len(parts),graphs=graphs,supports=cases,changes=orientations)


def resolvent(T, r, K):
    # Exponential steps of mean 1/2, multiplied by exp(r*time),
    # then averaged with q=1-1/K. The sum is I+2q(2/K-r-T)^(-1).
    n = len(T)
    shift = F(2,K)-r
    z = inv([[int(i==j)*shift-y for j,y in enumerate(row)] for i,row in enumerate(T)])
    return [[int(i==j)+2*(1-F(1,K))*y for j,y in enumerate(row)] for i,row in enumerate(z)]


def algebra(power):
    # A shared secondary eigenvalue defeats ordinary stationary aggregation.
    v = F(1,10**power)
    g = d*(1+v*v)/(1-v*v)
    omega = 2*d*v/(1-v*v)
    assert g*g-d*d==omega*omega
    eps, r, h = g-d, 1+g-omega, 1+g
    u = [eps/100,eps/50]
    z = [u[1],-u[0]]
    k = F(3,20)
    (T,M,w),ind = construct(u,z,k,h+2,g)
    result = verify(T,M,w,d,g)
    assert result["fwd"]==result["rev"]==[3,3]
    L = [[F(x,2) for x in row] for row in trans(ind)]
    W = [[F(ind[i][j])*(1-(-1)**i*u[j]) for j in range(2)] for i in range(4)]
    assert mm(L,W)==diag(col(2))
    agg = defect((T,M,w),ind)["difference"]
    assert agg
    levels = [2,7,10**(power//2),10**power]
    factors = {}
    for s in range(2):
        x,y = [(a,b),(b,a)][s]
        U = [[-h,h-x],[h-y,-h]]
        assert mm(mm(L,T[s]),W)==U
        assert mm(L,M[s])==mm(diag([x,y]),L)
        assert mm(M[s],W)==mm(W,diag([x,y]))
        assert mv(trans(W),w[s])==[F(1,2)]*2
        assert U[1-s][s]==eps
        for K in levels:
            H = resolvent(T[s],r,K)
            R = resolvent(U,r,K)
            assert mm(mm(L,H),W)==R
            S = prod(w[s],mv(H,col(4)))
            assert S==sum(mv(R,col(2)))/2
            assert S==K+F((K-1)*K,2)*(g-omega)/(1+K*omega)
            A = [p*t/S for p,t in zip(w[s],mv(H,col(4)))]
            D = [p/S for p in mv(trans(H),w[s])]
            assert min(A+D)>0 and sum(A)==sum(D)==1
            factors[s,K]=H,R,A,D,S
    count = 0
    for s,J,K in product(range(2),levels,levels):
        F0,B0,_,D,S = factors[s,J]
        F1,B1,A,_,Z = factors[1-s,K]
        cross = prod(D,mv(M[s],[q/p for q,p in zip(A,w[1-s])]))
        ref = sum(mv(mm(mm(B0,diag([(a,b),(b,a)][s])),B1),col(2)))/(2*S*Z)
        assert ref==cross
        H1,C1,A1,_,_ = factors[s,K]
        same = sum(v*y/p for v,y,p in zip(D,A1,w[s]))
        assert same==sum(mv(mm(B0,C1),col(2)))/(2*S*Z)
        count += 1
    return dict(parameter=v,eps=eps,omega=omega,levels=levels,tests=count,
                incorrect_stationary_aggregation=agg,checks=result)


if __name__=="__main__":
    counts = [possible(n) for n in range(1,5)]
    print(counts,flush=True)
    checks = [algebra(n) for n in (2,4,8,16)]
    emit("endpoints.json",dict(partitions=counts,networks=checks))
