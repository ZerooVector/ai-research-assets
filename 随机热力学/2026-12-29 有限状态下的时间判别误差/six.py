"""Six-site short-time optimum. All acceptance tests use exact rational arithmetic."""
from itertools import permutations, combinations, product
from math import isqrt
from arith import F, emit, shown

V = range(6)
II = range(12)
J = range(15)
TARGET = F(190156, 10**6)
FIRST = "111010101444"
SECOND = "000010101555"
CENTERS = [
    [7737167005,6864334342,4823085204,9339018441,10085568110,6634893661,4716916151,
     5724375634,9339018441,3959226649,4716916151,4823085204,6634893661,6864334342,7737167005],
    [7722651108,6573931152,5227985252,9776736093,9747831418,6256258376,8992481388,
     5279461291,5179412828,4095266022,4406258997,4328664510,7611615752,7280845867,7520599947],
    [7358640669,7358640669,4654012999,4654012999,9308025998,7358640669,4654012999,
     9308025998,4654012999,9308025998,4654012999,4654012999,7358640669,7358640669,7358640669]
]
RUNNER = [8368644519,6991922946,3746839890,9267382848,9840024507,6264642334,5246254615,
          6125130417,9267382847,4263470774,5246254610,3746839896,6264642339,6991922941,8368644517]


def dot(a,b):
    assert len(a)==len(b)
    return sum(x*y for x,y in zip(a,b))


def tr(A):
    return list(map(list,zip(*A,strict=True)))


def mul(A,B):
    C = tr(B)
    return [[dot(x,y) for y in C] for x in A]


def eye(n):
    return [[F(i==j) for j in range(n)] for i in range(n)]


def rref(A):
    A = [[F(x) for x in a] for a in A]
    idx = []
    for j in range(len(A[0])):
        k = len(idx)
        i = next((i for i in range(k,len(A)) if A[i][j]),None)
        if i is None:
            continue
        A[i],A[k] = A[k],A[i]
        A[k] = [z/A[k][j] for z in A[k]]
        for i in range(len(A)):
            if i!=k and A[i][j]:
                A[i] = [x-A[i][j]*y for x,y in zip(A[i],A[k])]
        idx.append(j)
        if len(idx)==len(A):
            break
    return A,idx


def inverse(A):
    ident = eye(len(A))
    B,idx = rref([x+y for x,y in zip(A,ident)])
    assert idx==list(range(len(A)))
    C = [r[len(A):] for r in B]
    assert mul(A,C)==ident
    return C


def pos(A):
    assert A==tr(A)
    if len(A)==1:
        return A[0][0]>0
    if len(A)==2:
        return A[0][0]>0 and A[0][0]*A[1][1]>A[0][1]**2
    while A:
        if A[0][0]<=0:
            return False
        A = [[v-r[0]*z/A[0][0] for v,z in zip(r[1:],A[0][1:])] for r in A[1:]]
    return True


def oriented():
    pairs = list(combinations(V,2))
    perms = [a+b for a in permutations(range(3)) for b in permutations(range(3,6))]
    seen = set()
    graphs = []
    total = 0
    for bits in product((0,1),repeat=15):
        ed = tuple(e[::1-2*t] for e,t in zip(pairs,bits))
        if [sum(i==x for i,j in ed) for x in V]!=[3,3,3,2,2,2]:
            continue
        total += 1
        if frozenset(ed) in seen:
            continue
        orbit = set()
        for a in perms:
            b = a[3:]+a[:3]
            orbit.add(frozenset((a[i],a[j]) for i,j in ed))
            orbit.add(frozenset((b[j],b[i]) for i,j in ed))
        assert not (orbit & seen)
        graphs.append((ed,len(orbit)))
        seen |= orbit
    assert total==len(seen) and len(graphs)==4
    return graphs


class Flow:
    def __init__(self,ed):
        self.ed = ed
        self.I = [[j for j,e in enumerate(ed) if e[i//6]==i%6] for i in II]
        self.L = [[F(j in a) for j in J] for a in self.I]
        self.orders = [list(permutations(a)) for a in self.I]
        assert len(self.orders[3])==2
        self.orders[3] = self.orders[3][:1]  # global order reversal
        self.cycles = []
        posns = {a:i for i,a in enumerate(ed)}
        for k in range(3,7):
            for v in permutations(V,k):
                if v[0]!=min(v):
                    continue
                h = [posns.get(e) for e in zip(v,v[1:]+v[:1])]
                if None not in h:
                    self.cycles.append(h)
        assert set(j for a in self.cycles for j in a)==set(J)
        M = [[F(1)]*15]+[[self.L[i][j]-self.L[i+6][j] for j in J] for i in range(1,6)]
        R,u = rref(M)
        f = [j for j in J if j not in u]
        assert len(f)==9
        K = eye(15)
        for j,a in zip(u,R):
            K[j] = [-x for x in a]
        self.K = [[a[j] for j in f] for a in K]
        assert all(not x for a in mul(M,self.K) for x in a)
        # Orthogonal projection to the affine hull, used only to make feasible test points.
        self.proj = mul(tr(M),inverse(mul(M,tr(M))))
        self.M = M

    def center(self,r):
        x = [F(t,sum(r)) for t in r]
        e = [F(i==0)-dot(a,x) for i,a in enumerate(self.M)]
        y = [v+dot(a,e) for v,a in zip(x,self.proj)]
        assert min(y)>0 and sum(y)==1 and self.p(y)[:6]==self.p(y)[6:]
        return y

    def p(self,w):
        return [sum(w[j] for j in a) for a in self.I]

    def q(self,w):
        return [[w[j]/s if j in a else F(0) for j in J] for a,s in zip(self.I,self.p(w))]

    def cycles_min(self,g):
        return min(sum(g[j] for j in c)/len(c) for c in self.cycles)

    def choose(self,key):
        assert len(key)==12
        return [a[int(j)] for a,j in zip(self.orders,key)]


def mids(a,q):
    x = F(0)
    z = {}
    for j in a:
        z[j] = x+q[j]/2
        x += q[j]
    assert x==1
    return z


def bias(o,Q):
    v = [F(0)]*15
    for i,(a,q) in enumerate(zip(o,Q)):
        for j,b in mids(a,q).items():
            v[j] += b if i<6 else -b
    return v


def cubic(data,w):
    Q = data.q(w)
    grad = [F(0)]*15
    for a,q in zip(data.I,Q):
        c = sum(q[j]**3 for j in a)
        for j in a:
            grad[j] += 3*q[j]**2/2-c
    assert sum(dot(w,[x**2 for x in q]) for q in Q)/2==dot(w,grad)
    return grad


def floor_s(x,B=10**5):
    return F((x*B)//1,B)


def ceil_s(x,B=10**5):
    return -floor_s(-x,B)


def root_upper(x,B=10**8):
    assert x>=0
    return F(isqrt((B*B*x)//1)+1,B)


def quad(A,x):
    return sum(a*dot(b,x) for a,b in zip(x,A))


def ellipsoid(data,w,b,y):
    # Each term dominates a constant times (dw_e-q_e dp_i)^2.
    E = eye(15)
    Q = data.q(w)
    Jt = []
    d = []
    for i,a in enumerate(data.I):
        for j in a:
            q = Q[i][j]
            Jt.append([r-q*s for r,s in zip(E[j],data.L[i])])
            d.append((q+y[j]/(2*b[i]))/b[i])
    Jt = mul(Jt,data.K)
    H = mul(tr(Jt),[[x*r for r in row] for row,x in zip(Jt,d)])
    assert pos(H)
    return mul(mul(data.K,inverse(H)),tr(data.K))


def coordinates(data,w,delta):
    p = data.p(w)
    a,b = [F(0)]*12,[F(1,3)]*12
    y = [F(0)]*15
    history = []
    for step in range(5):
        G = ellipsoid(data,w,b,y)
        r = [root_upper(delta*quad(G,l)) for l in data.L]
        b = [min(old,ceil_s(x+t)) for old,x,t in zip(b,p,r)]
        a = [max(old,floor_s(x-t)) for old,x,t in zip(a,p,r)]
        y = [max(y[j],floor_s(w[j]-root_upper(delta*G[j][j]))) for j in J]
        history.append([min(a),max(b),min(y)])
    assert min(y)>0 and min(a)>0
    return a,b,y,ellipsoid(data,w,b,y),history

def fixed_form(t,q,r,h,sign):
    # B^T diag(q0+r/2) B minus a diagonal second difference in cumulative variables.
    n = len(t)
    cols = [[F(i==j)-F(i==j+1) for j in range(n-1)] for i in range(n)]
    u = mul(tr(cols),[[x*(q[j]+r[j]/2) for x in a] for a,j in zip(cols,t)])
    for k in range(n-1):
        u[k][k] -= 3*sign*(h[t[k+1]]-h[t[k]])
    return u


def contact(data,o,w,h,r):
    # Gradient of the homogeneous fixed-dual objective. None if a positivity test fails.
    Q = data.q(w)
    grad = [F(0)]*15
    for i,(t,q) in enumerate(zip(o,Q)):
        sign = 1 if i<6 else -1
        if not pos(fixed_form(t,q,r[i],h,sign)):
            return None
        v = mids(t,q)
        k = {}
        f = F(0)
        back = F(0)
        for j in reversed(t):
            k[j] = (3*(q[j]**2-h[j]**2)/2
                    +6*sign*((v[j]+q[j]/2)*h[j]+back))
            back += q[j]*h[j]
            f += q[j]*(q[j]**2/2+6*sign*h[j]*v[j]-3*h[j]**2/2)
        a = f-sum(q[j]*k[j] for j in t)
        for j in t:
            grad[j] += k[j]+a
    g = cubic(data,w)
    tau = bias(o,Q)
    assert dot(w,grad)==dot(w,g)+3*sum(w[j]*h[j]*(2*tau[j]-h[j]) for j in J)
    return grad


def rank_test(data,w,a,b,y,U,W):
    # Prove the rank filter by testing two-by-two matrices for every list order.
    p = data.p(w)
    Q = data.q(w)
    assert max(x/z for x,z in zip(w,y))<=U
    for i in II:
        q = Q[i]
        for t in permutations(data.I[i]):
            n = len(t)
            c = [[F(k==l)-F(k==l+1) for l in range(n-1)] for k in range(n)]
            d = [[F(k==l,2)+F(k==l+1,2) for l in range(n-1)] for k in range(n)]
            h = mul(tr(c),[[x*(q[j]+y[j]/(2*b[i])) for x in z] for j,z in zip(t,c)])
            m = mul(tr(d),[[x*q[j] for x in z] for j,z in zip(t,d)])
            assert pos([[W*a[i]*x-p[i]*z for x,z in zip(u,v)] for u,v in zip(h,m)])


def screen(data,w,threshold):
    # Fixed integer edge costs rounded down. Only drop a branch if its prefix already fails.
    unit = 10**11
    Q = data.q(w)
    ids = [next(i for i in V if j in data.I[i]) for j in J]
    rs = [[mids(t,q) for t in orders] for q,orders in zip(Q,data.orders)]
    C = {}
    for i in range(6,12):
        for j in data.I[i]:
            C[j] = [[(unit*3*w[j]*(r[j]-s[j])**2)//1 for s in rs[i]] for r in rs[ids[j]]]
    scale = threshold*unit
    assert scale.denominator==1
    cut = int(scale)
    counts = [0]*7
    keep = []
    def walk(i,prefix,cost,options):
        counts[i-6] += 1
        if i==12:
            o = data.choose(prefix)
            tau = bias(o,Q)
            real = 3*sum(w[j]*tau[j]**2 for j in J)
            assert cost<=real*unit<cost+15
            if real<threshold:
                keep.append(prefix)
            return
        for k,add in enumerate(options[i-6]):
            if cost+add<cut:
                walk(i+1,prefix+str(k),cost+add,options)
    for row in product(*(range(len(r)) for r in rs[:6])):
        options = [[sum(C[j][row[ids[j]]][k] for j in data.I[i]) for k in range(len(rs[i]))]
                   for i in range(6,12)]
        walk(6,"".join(map(str,row)),0,options)
    return counts,keep


def process(num,ed,size):
    data = Flow(ed)
    w = data.center(CENTERS[min(num,2)])
    lower = data.cycles_min(cubic(data,w))
    summary = dict(representative=ed,orbit_after_degree_sort=size,
                   cycles=len(data.cycles),origin=w,cubic_bound=shown(lower,lower,14))
    if num>=2:
        assert lower>TARGET
        return summary
    delta = TARGET-lower
    a,b,y,G,history = coordinates(data,w,delta)
    U,W,threshold = [(F(7,2),F(11,10),F(5,100)),(F(13,10),F(9,10),F(3,1000))][num]
    rank_test(data,w,a,b,y,U,W)
    assert (U+6*W)*delta<threshold
    counts,keep = screen(data,w,threshold)
    summary.update(rounds_min_p_max_p_min_w=history,lower_p=a,upper_p=b,lower_w=y,
                   U=U,W=W,filter=threshold,visited_prefixes=counts,
                   orders_before_filter=6**6 * 2**5,orders_left=len(keep))
    if num==1:
        assert not keep
        return summary
    Q = data.q(w)
    req = [[y[j]/b[i] if j in data.I[i] else F(0) for j in J] for i in II]
    tests = {}
    for key in keep:
        if key==FIRST:
            continue
        o = data.choose(key)
        if key==SECOND:
            z = data.center(RUNNER)
            g = contact(data,o,z,bias(o,data.q(z)),req)
            assert g is not None
            low = data.cycles_min(g)
            assert low>TARGET
            tests[key] = ["runner",shown(low,low,12)[0]]
            continue
        tau = bias(o,Q)
        for t in [F(3,10),F(2,5),F(1,4),F(1,5),F(1,2)]:
            g = contact(data,o,w,[t*x for x in tau],req)
            if g is None:
                continue
            low = dot(g,w)-root_upper(delta*quad(G,g),10**12)
            if low>TARGET:
                tests[key] = [t,shown(low,low,12)[0]]
                break
        assert key in tests,key
    assert set(keep)==set(tests)|{FIRST} and SECOND in tests
    summary["screened_lower_bounds"] = tests
    return summary


def symmetric(z):
    a,b,c,f,g = z
    h = F(1,2)-a-2*b-c-2*f-g
    d = f+g+h-a
    e = a+b+c-d
    i = b+f-g-c
    return [a,b,c,d,e,f,g,h,d,i,g,c,f,b,a]


class Jet:
    """Second order Taylor coefficients (Hessian, not divided by two)."""
    def __init__(self,val,d=None,H=None):
        self.v = F(val)
        self.d = d if d is not None else [F(0)]*5
        self.H = H if H is not None else [[F(0)]*5 for _ in range(5)]

    def __add__(self,b):
        if not isinstance(b,Jet):
            b = Jet(b)
        return Jet(self.v+b.v, [x+y for x,y in zip(self.d,b.d)],
                   [[x+y for x,y in zip(a,c)] for a,c in zip(self.H,b.H)])
    __radd__ = __add__

    def __mul__(self,b):
        if not isinstance(b,Jet):
            b = Jet(b)
        return Jet(self.v*b.v, [self.v*y+b.v*x for x,y in zip(self.d,b.d)],
                   [[x*b.v+y*self.v+self.d[i]*b.d[j]+self.d[j]*b.d[i]
                     for j,(x,y) in enumerate(zip(a,c))] for i,(a,c) in enumerate(zip(self.H,b.H))])
    __rmul__ = __mul__

    def __sub__(self,b):
        return self+b*(-1)

    def __rsub__(self,b):
        return b+self*(-1)

    def __truediv__(self,b):
        if not isinstance(b,Jet):
            b = Jet(b)
        r = 1/b.v
        return self*Jet(r,[-x*r*r for x in b.d],
                        [[2*b.d[i]*b.d[j]*r**3-x*r*r for j,x in enumerate(a)] for i,a in enumerate(b.H)])


def objective(data,z):
    ww = symmetric([Jet(x,r) for x,r in zip(z,eye(5))])
    mid = [Jet(0) for j in J]
    cost = Jet(0)
    for i,a in enumerate(data.choose(FIRST)):
        p = sum(ww[j] for j in a)
        u = Jet(0)
        for j in a:
            v = ww[j]/p
            cost = cost+ww[j]*v*v/2
            mid[j] = mid[j]+(1 if i<6 else -1)*(u+v/2)
            u = u+v
    return cost+3*sum(w*m*m for w,m in zip(ww,mid))


def refine(data):
    z = [F(x,10**11) for x in [7536080511,6962346964,4677408050,6950297373,4617511941]]
    trace = []
    for digits in [21,40,78,108]:
        f = objective(data,z)
        assert pos(f.H)
        trace.append([digits,shown(f.v,f.v,25),shown(0,max(map(abs,f.d)),digits)[1]])
        z = [F(round((x-dot(a,f.d))*10**digits),10**digits) for x,a in zip(z,inverse(f.H))]
    return symmetric(z),trace

def solution(data):
    o = data.choose(FIRST)
    w,trace = refine(data)
    assert min(w)>F(4,100) and sum(w)==1
    p = data.p(w)
    assert p[:6]==p[6:] and min(p)>F(13,100)
    q = data.q(w)
    tau = bias(o,q)
    zero = [[F(0)]*15 for _ in II]
    grad = contact(data,o,w,tau,zero)
    assert grad is not None
    c = dot(w,grad)
    ell = data.cycles_min(grad)
    assert 0<c-ell<F(2,10**108) and c<TARGET
    m = [F(0)]*15
    margins = []
    for i,(t,r) in enumerate(zip(o,q)):
        B = fixed_form(t,r,zero[i],tau,1 if i<6 else -1)
        for j in range(len(B)):
            margins.append(B[j][j]-sum(abs(v) for k,v in enumerate(B[j]) if k!=j))
        for j,v in mids(t,r).items():
            m[j] += (v-F(1,2))/2
    assert min(margins)>F(18,100)
    assert min(m[j]-m[i] for a in o for i,j in zip(a,a[1:]))>F(1,5)
    assert dot(w,m)==0 and 12*sum(a*v*v for a,v in zip(w,m))==1-c
    rev = [data.ed.index((5-j,5-i)) for i,j in data.ed]
    assert all(tuple(rev[j] for j in a)==o[11-i] for i,a in enumerate(o))
    assert all(w[rev[j]]==w[j] and m[rev[j]]==m[j] for j in J)
    assert len(set(m))==9
    assert min(abs(x-y) for x in set(m) for y in set(m) if x!=y)>F(1,1000)
    return dict(orders=o,score=shown(1-c,1-ell,100),
                feasible_loss=c,lower_support=ell,support_width=shown(0,c-ell,110)[1],
                contact_diagonal_margin=shown(min(margins),min(margins),15),
                stationary_mass=p[:6],weights=w,centered_quantiles=m,gradient=grad,
                ordered_pairs=data.ed,reflections=rev,Newton_trace=trace)


def run():
    assert F(13,72)+F(1,35)*(F(17,32)-F(13,72))>TARGET
    assert (2-F(4,35))**3/32>TARGET
    groups = oriented()
    assert sum(n for _,n in groups)==132
    stats = [process(i,ed,n) for i,(ed,n) in enumerate(groups)]
    opt = solution(Flow(groups[0][0]))
    return dict(rejection_cutoff=TARGET,orientations=stats,optimum=opt)


if __name__=="__main__":
    emit("six.json",run())
