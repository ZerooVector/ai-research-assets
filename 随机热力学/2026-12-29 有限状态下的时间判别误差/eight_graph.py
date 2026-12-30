"""Exact graph generation and flow coordinates for the eight-state problem."""
from itertools import product, permutations, combinations
from fractions import Fraction as F
from six import rref, inverse, mul, tr, eye, dot

V = range(8)
I = range(16)
J = range(28)
TARGET = F(90066, 10**6)
WIN = (3, 5, 2, 20, 1, 1, 3, 4, 1, 1, 3, 4, 3, 5, 2, 20)


def inner():
    pairs = list(combinations(range(4), 2))
    seen, out = set(), []
    for bits in product([0,1], repeat=6):
        g = tuple(e[::1-2*t] for e,t in zip(pairs, bits))
        if frozenset(g) in seen:
            continue
        autom = []
        for p in permutations(range(4)):
            h = frozenset((p[i],p[j]) for i,j in g)
            seen.add(h)
            if frozenset(g)==h:
                autom.append(p)
        out.append((tuple(sorted(g)), autom,
                    tuple(4-sum(l==i for l,j in g) for i in range(4))))
    assert len(seen)==64 and len(out)==4
    return out


def graphs():
    options = inner()
    rng = range(4)
    records = []
    for i,(A,a,t1) in enumerate(options):
        for j,(B,b,t2) in enumerate(options[:i+1]):
            seen = set()
            base = A+tuple((v+4,u+4) for u,v in B)
            for rows in product(*(list(combinations(rng,t)) for t in t1)):
                if any(sum(k in row for row in rows)!=t2[k] for k in rng):
                    continue
                chosen = frozenset((u,v) for u,row in enumerate(rows) for v in row)
                if chosen in seen:
                    continue
                start = len(seen)
                for p,q in product(a,b):
                    seen.add(frozenset((p[u],q[v]) for u,v in chosen))
                    if i==j:
                        seen.add(frozenset((q[v],p[u]) for u,v in chosen))
                orbit = (len(seen)-start)*(24//len(a))*(24//len(b))*(2 if i!=j else 1)
                graph = base+tuple((u,4+v) if (u,v) in chosen else (4+v,u)
                                   for u,v in product(rng,repeat=2))
                assert len({tuple(sorted(e)) for e in graph})==28
                assert [sum(u==t for u,v in graph) for t in V]==[4]*4+[3]*4
                records.append((graph,orbit))
    assert len(records)==50
    return records


class Flow:
    def __init__(self, ed):
        self.ed = ed
        self.rows = [[j for j,e in enumerate(ed) if e[i//8]==i%8] for i in I]
        self.L = [[int(j in a) for j in J] for a in self.rows]
        self.orders = [list(permutations(a)) for a in self.rows]
        # Global reversal of all order lists.
        assert len(self.orders[4])==6
        self.orders[4] = self.orders[4][:3]
        self.M = [[1]*28]+[[self.L[i][j]-self.L[i+8][j] for j in J] for i in range(1,8)]
        R,pivot = rref(self.M)
        free = [j for j in J if j not in pivot]
        assert len(free)==20
        K = eye(28)
        for j,a in zip(pivot,R):
            K[j] = [-x for x in a]
        self.K = [[a[j] for j in free] for a in K]
        assert all(not x for a in mul(self.M,self.K) for x in a)
        self.proj = mul(tr(self.M),inverse(mul(self.M,tr(self.M))))

    def center(self, raw):
        assert len(raw)==28 and all(type(x)==int for x in raw)
        x = [F(t,sum(raw)) for t in raw]
        e = [F(i==0)-dot(a,x) for i,a in enumerate(self.M)]
        y = [v+dot(a,e) for v,a in zip(x,self.proj)]
        assert min(y)>0 and sum(y)==1 and self.p(y)[:8]==self.p(y)[8:]
        return y

    def p(self,w):
        return [sum(w[j] for j in a) for a in self.rows]

    def normalized(self,w):
        return [[w[j]/s if j in a else F(0) for j in J]
                for a,s in zip(self.rows,self.p(w))]

    def choose(self,key):
        assert len(key)==16
        return [a[int(j)] for a,j in zip(self.orders,key)]

    def support(self,g):
        # Explicit feasible vertex potentials based on the affine projection.
        m = [dot(v,g) for v in tr(self.proj)]
        phi = [F(0)]+[-v for v in m[1:]]
        reduced = [g[e]+phi[i]-phi[j] for e,(i,j) in enumerate(self.ed)]
        return min(reduced),phi


def cubic(data,w):
    q = data.normalized(w)
    grad = [F(0)]*28
    for a,r in zip(data.rows,q):
        s = sum(r[j]**3 for j in a)
        for j in a:
            grad[j] += 3*r[j]**2/2-s
    assert dot(w,grad)==sum(dot(w,[x**2 for x in r]) for r in q)/2
    return grad


def differences(o,q):
    out = [F(0)]*28
    for i,(a,r) in enumerate(zip(o,q)):
        s = F(0)
        for j in a:
            out[j] += (1 if i<8 else -1)*(s+r[j]/2)
            s += r[j]
        assert s==1
    return out
