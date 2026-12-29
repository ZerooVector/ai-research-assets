"""Enumerate possible supports of average endpoint laws in one sign with five states."""
from itertools import combinations, product
from collections import Counter
from functools import lru_cache
from endpoints import all_partitions, refines, pieces
from verify import emit


def subsets(n):
    return tuple(frozenset(s) for k in range(1,n) for s in combinations(range(n),k))


def explore(n=5):
    parts = all_partitions(n)
    ss = subsets(n)
    single = tuple(range(n))
    @lru_cache(None)
    def options(t,old):
        return [(i,j) for i in ss for j in ss if i.isdisjoint(j) and pieces(t,i)==pieces(t,j)
                and pieces(old,i).isdisjoint(pieces(old,j))
                and (old==single or all(t.count(k)>2 for k in pieces(t,i)))]
    pairs = [(p,q) for p in parts for q in parts if len(set(p))>len(set(q)) and refines(p,q)]
    for p,q in pairs:
        if len(set(p))==n:
            continue
        for r0,r in pairs:
            if r0!=q:
                continue
            choices = [options(p,single),options(q,p),options(r,q)]
            for sequence in product(*choices):
                A,D = (frozenset.union(*(t[h] for t in sequence)) for h in range(2))
                if A & D or not pieces(p,sequence[1][0]|sequence[2][0]).isdisjoint(
                        pieces(p,sequence[1][1]|sequence[2][1])):
                    continue
                yield (p,q,r),sequence,A,D


def count():
    cnt = Counter()
    samp = {}
    for parts,seq,A,D in explore():
        key = f"{len(A)},{len(D)};"+",".join(str(len(u))+str(len(v)) for u,v in seq)
        cnt[key] += 1
        samp.setdefault(key,dict(parts=parts,seq=[[sorted(u),sorted(v)] for u,v in seq]))
    result = dict(total=sum(cnt.values()),cases=dict(sorted(cnt.items())),examples=samp)
    return result


if __name__=="__main__":
    data = count()
    print(data["total"],data["cases"])
    emit("five.json",data)
