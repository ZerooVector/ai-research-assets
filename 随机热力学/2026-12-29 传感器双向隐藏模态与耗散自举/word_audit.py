"""Independent finite exclusions for the three-letter test in each direction.

No graph routines or counts are read from the first enumeration.
"""
from itertools import product, combinations
from collections import Counter
from functools import lru_cache
from verify import emit


def subsets(h):
    for k in range(len(h)+1):
        for s in combinations(sorted(h),k):
            yield frozenset(s)


def component_numbers(c, left):
    # Both classes are present in each part. Only <=5 points are used.
    for one in subsets(c):
        if min(c) not in one:
            continue
        if all((not p) or (p & left and p-left) for p in (one,c-one)):
            yield {v:int(v in one) for v in c}


@lru_cache(None)
def constraints(left,right,h,k):
    full = left|right
    low = range(k+1)
    high = range(k+1,3)
    opt = []
    for before in subsets(full-h):
        after = full-h-before
        for partx,party in product(component_numbers(h,left),repeat=2):
            store = set()
            for src,dst,split in ((left,right,partx),(right,left,party)):
                for i,j in product(src,dst):
                    if i in h and j in h:
                        labels = low if split[i]==split[j] else high
                    elif (i in after and j in h|before) or (i in h and j in before):
                        labels = high
                    else:
                        labels = range(3)
                    for level in labels:
                        store.add((i,level,j))
            opt.append(frozenset(store))
    return opt


def first_missing(edges, left, right, k):
    # Directly test short words, in increasing length, with a fixed cap.
    L = left|right
    jump = {(i,h):set() for i in L for h in range(k+1)}
    for i,h,j in edges:
        if i in L and j in L and h<=k:
            jump[i,h].add(j)
    groups = [[left,right]]
    for length in range(1,8):
        nxt = []
        for start,h in product(groups[-1],range(k+1)):
            end = set().union(*(jump[i,h] for i in start))
            if not end:
                return length
            if end not in nxt:
                nxt.append(end)
        groups.append(nxt)
    return 0


def no_branch(edges,L,R,h):
    # For each outside intermediate vertex split between no lower
    # outgoing step and no lower incoming step from the old set.
    # This test uses k=0 only.
    bad = []
    for no_out in subsets(R-h):
        no_in = R-h-no_out
        e = [(i,t,j) for i,t,j in edges if t or
             (i not in no_out and not (i in h and j in no_in))]
        realizable = {(i,t,u) for i,t,j in e if i in L for p,u,q in e if p==j}
        missing = set(product(L,range(3),range(3)))-realizable
        if not missing:
            return False
        bad.append(min(missing))
    return bool(bad)


def run(a,b):
    L = frozenset(range(a))
    R = frozenset(range(a,a+b))
    U = L|R
    history = Counter()
    for s in subsets(U):
        if not (s&L and s&R):
            continue
        for t in subsets(U-s):
            h = s|t
            for m,n in product(constraints(L,R,s,0),constraints(L,R,h,1)):
                e = m&n
                gap = first_missing(e,L,R,2)
                if gap:
                    history["full_"+str(gap)] += 1
                    continue
                short = first_missing(e,L&s,R&s,0) or first_missing(e,L&h,R&h,1)
                if short:
                    history["old_"+str(short)] += 1
                    continue
                assert len(L)==2
                assert no_branch(e,L,R,s)
                assert no_branch([(v,h,u) for u,h,v in e],L,R,s)
                history["two_tests"] += 1
    return dict(a=a,b=b,total=sum(history.values()),rejected=dict(sorted(history.items())))


if __name__=="__main__":
    results = [run(a,n-a) for n in range(2,6) for a in range(1,n//2+1)]
    print(results)
    emit("word_audit.json",results)
