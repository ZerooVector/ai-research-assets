"""Finite four-state machines, with outward interval checks on the true jump law."""
from arith import F, S, shown, exp_range, emit, ceil
from ring_check import exact_ring, W
from itertools import permutations,product
from collections import defaultdict


def opt(t):
    return 3*t*(t**3+9*t**2+11*t+4)/(4*(t+1)**2*(2*t+1)*(3*t+2))


def polynomial(t):
    return 35*t**5+53*t**4-3*t**3-51*t*t-36*t-8


def certify():
    a,b = F(1),F(2)
    for _ in range(130):
        c = (a+b)/2
        if polynomial(c)>0:
            b = c
        else:
            a = c
    assert polynomial(a)<0<polynomial(b)
    def num(t):
        return 3*t*(t**3+9*t*t+11*t+4)
    def den(t):
        return 4*(t+1)**2*(2*t+1)*(3*t+2)
    assert num(a)/den(b)>F(5,16)==opt(F(1))
    return dict(parameter=shown(a,b,18),optimal_ratio=shown(num(a)/den(b),num(b)/den(a),18))


EDGES = [(0,1),(0,2),(1,2),(1,3),(2,3),(3,0)]


def labels():
    pairs = [(i,j) for i in range(4) for j in range(i+1,4)]
    allgraphs = set()
    for signs in product([0,1],repeat=6):
        edges = frozenset((j,i) if s else (i,j) for s,(i,j) in zip(signs,pairs))
        if len({i for i,j in edges})==len({j for i,j in edges})==4:
            allgraphs.add(edges)
    assert allgraphs=={frozenset((f[i],f[j]) for i,j in EDGES) for f in permutations(range(4))}
    return len(allgraphs)


def mark(t):
    w = [1+t,t,F(1),t,1+t,1+2*t]
    assert all(sum(w[e] for e,(i,j) in enumerate(EDGES) if i==v)
               ==sum(w[e] for e,(i,j) in enumerate(EDGES) if j==v) for v in range(4))
    a = [F(0)]+[r*s/(r+s) for r,s in zip(w[:4],w[1:5])]+[F(0)]
    d = [(-1)**i*(a[i]+a[i+1]) for i in range(5)]+[F(0)]
    assert sum(d)==0
    y = [r/(4*s) for r,s in zip(d,w)]
    assert max(map(abs,y))<F(1,2)
    assert 12*sum(r*s*s for r,s in zip(w,y))/sum(w)==opt(t)
    return w,y


def tanh(z):
    l,r = exp_range(2*z)
    return F(l-S,l+S),F(r-S,r+S)


def unit(v):
    return F((v*S)//1,S)


def setup(x,t):
    # d at the paper's v=1. The rational approximation is part of the trial.
    a,b = tanh(F(1))
    m0,m1 = 2*a,2*b
    d = unit(a+1-b*b)
    w,y = mark(t)
    offset = [unit(x*d*v/2) for v in y]
    def target(z):
        p = [1+z+r for r in offset]
        u = [tanh(q) for q in p]
        r0 = sum(v*(2*q-m1/l) for v,q,(l,u1) in zip(w,p,u))
        r1 = sum(v*(2*q-m0/u1) for v,q,(l,u1) in zip(w,p,u))
        return r0,r1
    lo,hi = F(-1,10),F(1,10)
    assert target(lo)[1]<0<target(hi)[0]
    for _ in range(68):
        mid = (lo+hi)/2
        r,s = target(mid)
        if s<0:
            lo = mid
        elif r>0:
            hi = mid
        else:
            break
    assert target(lo)[1]<0<target(hi)[0] and hi-lo<F(1,10**19)
    left = [tanh(1+lo+r)[0] for r in offset]
    right = [tanh(1+hi+r)[1] for r in offset]
    assert min(left)>0 and max(right)<1
    # Unnormalized outgoing rates are c_e*(1/u_e +/- 1)/2.
    flow = [[F(0)]*4 for _ in range(4)]
    upper = [[F(0)]*4 for _ in range(4)]
    index = {}
    for i,(a,b) in enumerate(EDGES):
        for f,g,sign in [(a,b,1),(b,a,-1)]:
            flow[f][g] = w[i]*(1/right[i]+sign)/2
            upper[f][g] = w[i]*(1/left[i]+sign)/2
            index[f,g] = (sign,sign*int(offset[i]*S))
    den = list(map(sum,upper))
    pi = [sum(row)*S//sum(den) for row in flow]
    P = [[v*S//c for v in row] for c,row in zip(den,flow)]
    assert min(pi)>0 and sum(pi)<=S
    assert all(sum(row)<=S and min(row[i] for i in range(4) if i!=k)>0 for k,row in enumerate(P))
    return dict(shift=[lo,hi],offset=offset,net=w,stationary_floor=pi,transition_floor=P),index


def compute(x,t,cut):
    setup_data,idx = setup(x,t)
    lo,hi = setup_data['shift']
    pi,P = setup_data["stationary_floor"],setup_data["transition_floor"]
    probs = {(i,0,0):a*exp_range(-x)[0]//S for i,a in enumerate(pi)}
    total=ties=negative=amb=0
    for k in range(cut+1):
        following = defaultdict(int)
        for (s,count,offset),val in probs.items():
            total += val
            if count==offset==0:
                ties += val
            else:
                left,right = sorted((count*(1+lo)+F(offset,S),count*(1+hi)+F(offset,S)))
                if right<0:
                    negative += val
                elif left<=0:
                    amb += val
            if k==cut:
                continue
            for j,p in enumerate(P[s]):
                if j!=s:
                    a,b = idx[s,j]
                    following[j,count+a,offset+b] += val*p
        den = S*x.denominator*(k+1)
        probs = {i:v*x.numerator//den for i,v in following.items() if v*x.numerator>=den}
    loss = S-total+amb
    assert 0<=loss<10**12 and amb==0
    p = F(2*negative+ties,2*S)
    q = p+F(loss,S)
    base = exact_ring(x,1,[(1,W)],cut)
    # Reconstruct its interval from integer counts, before display rounding.
    l = F(2*base["negative_floor"]+base["tie_floor"],2*S)
    u = l+F(base["missing_units"],S)
    a,b = tanh(F(1))
    c0,c1 = (1-b*b)*(1+a-b*b)/48,(1-a*a)*(1+b-a*a)/48
    assert l>q
    ratio = shown(2*(l-q)/(c1*x**3),2*(u-p)/(c0*x**3),10)
    return dict(x=x,cut=cut,t=t,**setup_data,missing_units=loss,uncertain_sign=amb,
                tie_floor=ties,negative_floor=negative,error=shown(p,q,17),
                homogeneous=shown(l,u,17),scaled_improvement=ratio)


if __name__=="__main__":
    data = dict(tournaments=labels(),**certify(),rows=[])
    print(data,flush=True)
    for t in [F(1),F("1.037899160028824")]:
        for i,cut in [(1,22),(2,17),(3,15),(4,13),(6,10),(8,9),(10,8),(12,7)]:
            r = compute(F(1,2**i),t,cut)
            data["rows"].append(r)
            print(t,i,r["error"],r["scaled_improvement"],flush=True)
    emit("four.json",data)
