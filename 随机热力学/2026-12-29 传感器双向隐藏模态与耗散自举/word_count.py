"""Necessary tests for alternating words at successively larger time scales."""
from itertools import product, combinations
from functools import lru_cache
from collections import Counter
from verify import emit


def full_shift(a,b,x,y,m):
    """Test every finite alternating word by the subset automaton."""
    pairs = [tuple(product(range(a),range(a,a+b))),tuple(product(range(a,a+b),range(a)))]
    nx = [[ix for ix,cols in enumerate(x) if (cols>>k)&1] for k in range(m)]
    ny = [[iy for iy,cols in enumerate(y) if (cols>>k)&1] for k in range(m)]
    queue = [(0,(1<<a)-1),(1,((1<<b)-1)<<a)]
    seen = set(queue)
    while queue:
        s,mask = queue.pop()
        for active in (nx,ny)[s]:
            out = 0
            for q in active:
                i,j = pairs[s][q]
                if (mask >> i)&1:
                    out |= 1<<j
            if not out:
                return False
            if (1-s,out) not in seen:
                seen.add((1-s,out))
                queue.append((1-s,out))
    return True

def singleton_count(a,b,m):
    # With at most one letter on every directed edge, fixed alternating
    # words with l pairs have at most a*(a*b)**l paths.
    l = 1
    if a*b>=m*m:
        return None
    while a*(a*b)**l>=m**(2*l):
        l += 1
    return dict(a=a,b=b,alphabet=m,pairs=l,words=m**(2*l),paths=a*(a*b)**l)

def lower_bounds(m):
    out = [singleton_count(a,n-a,m) for n in range(2,2*m)
           for a in range(1,n//2+1)]
    assert all(entry and entry["words"]>entry["paths"] for entry in out)
    # a=b=m can realize every word by the destination labelling.
    x = y = tuple(1<<i for _ in range(m) for i in range(m))
    assert full_shift(m,m,x,y,m)
    assert not full_shift(m,m,x,tuple(t&~1 for t in y),m)
    return out

def parts(u,v):
    # For at most five states: one connected component, or two bicolour blocks.
    yield (u|v,)
    for i in range(1,len(u)+1):
        for j in range(1,len(v)+1):
            for a,b in product(combinations(u,i),combinations(v,j)):
                t = frozenset(a+b)
                if min(u) not in t or i==len(u) or j==len(v):
                    continue
                yield t,(u|v)-t


def settings(a,b,m,allow_cycles=True):
    from itertools import permutations
    assert a<=b and a+b<=5 and 1<=m<=3
    U = frozenset(range(a))
    V = frozenset(range(a,a+b))
    edges = (tuple(product(sorted(U),sorted(V))),tuple(product(sorted(V),sorted(U))))
    @lru_cache(None)
    def choices(i,j,k):
        u = frozenset(range(i))
        v = frozenset(range(a,a+j))
        S = u|v
        old = (1<<(k+1))-1
        new = 1<<(k+1)
        all_labels = (1<<m)-1
        higher = all_labels ^ (old|new)
        # States reachable from S via old letters cannot return to S.
        res = []
        R = sorted((U|V)-S)
        if allow_cycles:
            orders = (dict.fromkeys(S,0)|dict(zip(R,vals)) for vals in product([-1,1],repeat=len(R)))
        else:
            orders = ({t:order.index(-1 if t in S else t) for t in U|V}
                      for order in permutations([-1]+R))
        for pos in orders:
            opts = []
            for ef in edges:
                masks = []
                for partition in parts(u,v):
                    mask = []
                    for x,y in ef:
                        if x in S and y in S:
                            same = any(x in c and y in c for c in partition)
                            mask.append(old if same else new|higher)
                        else:
                            mask.append(all_labels if pos[x]<=pos[y] else new|higher)
                    masks.append(tuple(mask))
                opts.append(masks)
            res.extend(product(*opts))
        return res
    def rec(i,j,k,x,y,chain):
        if k==m-1:
            yield x,y,chain+((a,b),)
            return
        for r,t in product(range(i,a+1),range(j,b+1)):
            for p,q in choices(r,t,k):
                x1 = tuple(h&l for h,l in zip(x,p,strict=True))
                y1 = tuple(h&l for h,l in zip(y,q,strict=True))
                if not full_shift(a,b,x1,y1,m):
                    continue
                xx = tuple(x1[i*b+j] for i in range(r) for j in range(t))
                yy = tuple(y1[j*a+i] for j in range(t) for i in range(r))
                if not full_shift(r,t,xx,yy,k+1):
                    continue
                yield from rec(r,t,k+1,x1,y1,chain+((r,t),))
    yield from rec(1,1,0,((1<<m)-1,)*(a*b),((1<<m)-1,)*(a*b),())

def continuum(x,y,chain):
    # All A vertices allow every continuation. A B vertex is called live at k
    # iff some old Y letter leaves it. Exhaust all such choices at each k.
    a,b = chain[-1]
    m = len(chain)
    for k,(r,t) in enumerate(chain):
        failed = []
        for mask in range(1<<b):
            if (mask+1)%(1<<t):
                continue
            def valid(i,j,h,l):
                if not (x[i*b+j]>>h)&1:
                    return False
                if not any((y[j*a+z]>>l)&1 for z in range(a)):
                    return False
                live = (mask>>j)&1
                if not live and l<=k:
                    return False
                if live and j>=t and i<r and h<=k:
                    return False
                return True
            for i,h,l in product(range(a),range(m),range(m)):
                if not any(valid(i,j,h,l) for j in range(b)):
                    failed.append(dict(mask=mask,state=i,first=h,second=l))
                    break
            else:
                break
        else:
            return dict(k=k,failed=failed)
    return None


def reverse(x,y,a,b):
    return tuple(y[j*a+i] for i in range(a) for j in range(b)),tuple(
                 x[i*b+j] for j in range(b) for i in range(a))


def count():
    figures = []
    remaining = []
    for b in range(1,5):
        for a in range(1,min(b,5-b)+1):
            data = list(settings(a,b,3))
            no_cycles = list(settings(a,b,3,False))
            assert not no_cycles
            groups = Counter(q for _,_,q in data)
            figures.append(dict(a=a,b=b,no_cycles=len(no_cycles),tested=len(data),
                                chains=[dict(chain=q,n=n) for q,n in sorted(groups.items())]))
            for x,y,q in data:
                assert (a,b)==(2,3)
                back = reverse(x,y,a,b)
                out = continuum(x,y,q)
                inc = continuum(*back,q)
                remaining.append(dict(x=x,y=y,chain=q,future_gap=out,past_gap=inc))
    return dict(figures=figures,remaining=remaining,counts=[lower_bounds(m) for m in range(2,6)])

if __name__=="__main__":
    result = count()
    print(result["figures"])
    survivors = result["remaining"]
    assert len(survivors)==14
    assert all(v["future_gap"] and v["past_gap"] for v in survivors)
    emit("word_count.json",result)
