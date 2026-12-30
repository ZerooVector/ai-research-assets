"""Independent checks on the discrete screen and the winning flow. Does not import six."""
from arith import ROOT,F,emit,shown
from itertools import combinations,permutations,product
from collections import Counter
import json


def all_graphs(records):
    pairs = list(combinations(range(6),2))
    left = set()
    raw = []
    for b in range(1<<15):
        e = tuple((j,i) if (b>>r)&1 else (i,j) for r,(i,j) in enumerate(pairs))
        d = Counter(x for x,y in e)
        if sorted(d.values())==[2,2,2,3,3,3]:
            left.add(frozenset(e))
    for rec in records:
        e = rec["representative"]
        orbit = {frozenset((w[x],w[y]) if t else (w[y],w[x]) for x,y in e)
                 for w in permutations(range(6)) for t in (True,False)}
        assert len(orbit)==20*rec["orbit_after_degree_sort"] and orbit<=left
        raw.append(len(orbit))
        left -= orbit
    assert not left
    return raw


def rows(e):
    return [[k for k,pair in enumerate(e) if pair[side]==i] for side in [0,1] for i in range(6)]


def rank_check(rec):
    # Scan all full orders. Integer truncation is used only for rejecting large costs.
    es = rec["representative"]
    w = list(map(F,rec["origin"]))
    orders = [list(permutations(a)) for a in rows(es)]
    orders[3] = orders[3][:1]
    def md(t,j):
        r = t.index(j)
        return (sum(w[k] for k in t[:r])+w[j]/2)/sum(w[k] for k in t)
    cut = F(rec["filter"])
    base = 10**10
    costs = []
    for j,(i,k) in enumerate(es):
        costs.append([[3*w[j]*(md(a,j)-md(b,j))**2 for b in orders[k+6]] for a in orders[i]])
    keep = set()
    count = 0
    row = [range(len(a)) for a in orders]
    for a in product(*row[:6]):
        cost = [[sum((base*costs[j][a[x]][b])//1 for j,(x,y) in enumerate(es) if y==i)
                 for b in row[i+6]] for i in range(6)]
        # Split after the second column of the incoming lists.
        h = [x+y for x in cost[0] for y in cost[1]]
        t = [p+q+r+s for p,q,r,s in product(*cost[2:])]
        small = int(cut*base)
        for i,z in enumerate(h):
            count += len(t)
            for j,k in enumerate(t):
                if z+k>=small:
                    continue
                lead = divmod(i,len(cost[1]))
                tail = []
                for n in range(5,1,-1):
                    j,v = divmod(j,len(cost[n]))
                    tail.append(v)
                b = lead+tuple(tail[::-1])
                true_cost = sum(costs[l][a[x]][b[y]] for l,(x,y) in enumerate(es))
                assert z+k<=true_cost*base<z+k+15
                if true_cost<cut:
                    keep.add("".join(map(str,a+b)))
    assert count==rec["orders_before_filter"]==1492992
    expected = set(rec.get("screened_lower_bounds",{}))
    if expected:
        expected.add("111010101444")
    assert keep==expected
    return [count,len(keep)]


def recompute(sol):
    w = list(map(F,sol["weights"]))
    es = sol["ordered_pairs"]
    y = list(map(F,sol["centered_quantiles"]))
    assert sum(w)==1 and min(w)>0
    ids = rows(es)
    p = [sum(w[j] for j in a) for a in ids]
    assert p[:6]==p[6:]==list(map(F,sol["stationary_mass"]))
    # Differentiate the direct signed-rank score through a pair of edges.
    d = [F(0)]*15
    A = [F(0)]*15
    for i,a in enumerate(ids):
        assert sorted(a,key=y.__getitem__)==sol["orders"][i]
        for u,v in combinations(a,2):
            j,k = sorted((u,v),key=y.__getitem__)
            c = w[j]*w[k]/p[i]
            d[j] -= c
            d[k] += c
            # An order is held fixed, so the derivative of 3/4 sum d^2/w
            # has multiplier 6(y_k-y_j) for the pair.
            alpha = 6*(y[k]-y[j])*c
            for l in a:
                A[l] -= alpha/p[i]
            A[j] += alpha/w[j]
            A[k] += alpha/w[k]
    assert d==[4*v*z for v,z in zip(w,y)]
    score = F(3,4)*sum(m*m/z for m,z in zip(d,w))
    g = [1-a+12*v*v for a,v in zip(A,y)]
    # The losses 1-R and the sum of local terms have the same homogeneous
    # extension to unbalanced edge weights since the two sets of masses sum to two.
    assert g==list(map(F,sol["gradient"]))
    assert 1-score==F(sol["feasible_loss"])
    ell = F(sol["lower_support"])
    # A circulation bound is a shortest path potential, checked on every edge.
    pot = [F(0)]*6
    for _ in range(5):
        old = pot.copy()
        for j,(a,b) in enumerate(es):
            pot[b] = min(pot[b],old[a]+g[j]-ell)
    assert all(g[j]-ell+pot[a]-pot[b]>=0 for j,(a,b) in enumerate(es))
    assert 0<1-ell-score<F(2,10**108)
    assert shown(score,1-ell,100)==sol["score"]
    # Two independent equalities for each list, checked in interval coordinates.
    m = {}
    for i,t in enumerate(sol["orders"]):
        u = F(0)
        for j in t:
            m[i,j] = u+w[j]/(2*p[i])
            u += w[j]/p[i]
        assert u==1
    h = [m[a,j]-m[6+b,j] for j,(a,b) in enumerate(es)]
    a0 = []
    for i,t in enumerate(sol["orders"]):
        n = len(t)-1
        for k in range(n):
            s = 1 if i<6 else -1
            a = w[t[k]]/p[i] if k==0 else F(0)
            b = w[t[k+1]]/p[i] if k==n-1 else F(0)
            a0.append(a+b+3*s*(h[t[k]]-h[t[k+1]]))
    assert min(a0)>F(18,100)
    assert shown(min(a0),min(a0),15)==sol["contact_diagonal_margin"]
    return dict(score=sol["score"],potentials=pot,certificate_edges=len(es),
                rank_pairs=sum(len(a)*(len(a)-1)//2 for a in ids),minimum_margin=sol["contact_diagonal_margin"])


def check():
    src = json.loads((ROOT/"six.json").read_bytes())
    rec = src["orientations"]
    return dict(from_all_tournaments=all_graphs(rec),
                full_rankings=[rank_check(x) for x in rec[:2]],
                independent_score_and_gradient=recompute(src["optimum"]))


if __name__=="__main__":
    emit("six_audit.json",check())
