"""Exhaustive finite graph classification with exact integer masks."""
import json
from collections import Counter
from pathlib import Path
from itertools import combinations, product
import sys

ROOT=Path(__file__).resolve().parent
V=range(4)
EDGES=list(combinations(V,2))


def comp(G,x):
    seen={x}
    while True:
        more=seen.union(*(G[k] for k in seen))
        if seen==more:
            return frozenset(seen)
        seen=more


def graph(mask):
    g=[set() for i in V]
    for k,(i,j) in enumerate(EDGES):
        if mask>>k & 1:
            g[i].add(j)
            g[j].add(i)
    return g


def packed(g):
    return sum(1<<k for k,(i,j) in enumerate(EDGES) if j in g[i])


def classify(g,pos):
    parts=set(comp(g,x) for x in V)
    if any(not C&pos for C in parts):
        return "unused"
    if not any(g[x]&pos for x in pos):
        return "no cut pair"
    if len(parts)>1:
        if max(map(len,parts))<=2:
            return "small blocks"
        C=max(parts,key=len)
        return "three plus one"
    if all(len(t)==2 for t in g):
        return f"cycle {len(pos)}"
    if sum(map(len,g))==6:
        return "star" if max(map(len,g))==3 else "path"
    if sum(map(len,g))==8:
        return "triangle tail"
    return "diamond" if sum(map(len,g))==10 else "complete"


def candidates(g,pos):
    # If i carries no cut it can inherit the cut of a dominating neighbor l.
    for i in set(V)-pos:
        for l in pos&g[i]:
            if g[i]-{l}<=g[l]:
                yield [i,l]


def close(g,pos):
    # An exact rotation also adds the missing links to neighbors of l.
    chain=[]
    old=(len(pos),packed(g))
    while True:
        choices=sorted(candidates(g,pos))
        if not choices:
            return chain
        i,l=choices[0]
        pos.add(i)
        for k in g[l]-{i}:
            g[i].add(k)
            g[k].add(i)
        chain.append([i,l])
        nxt=(len(pos),packed(g))
        assert nxt>old
        old=nxt


def check_case(g,pos,label):
    if label in ("cycle 4","cycle 2","cycle 3"):
        assert all(len(g[i])==2 for i in V)
        assert len(pos)==int(label[-1])
        assert any(g[i]&pos for i in pos)
    elif label=="path":
        order=sorted(len(g[i]) for i in V)
        assert order==[1,1,2,2]
        if len(pos)<4:
            missing=[i for i in set(V)-pos if len(g[i])==2]
            assert len(missing)==1
            i=missing[0]
            l=next(l for l in g[i] if len(g[l])==2)
            assert l in pos and (g[l]-{i})<=pos
    elif label=="triangle tail":
        l=next(i for i in V if len(g[i])==3)
        assert all(i in pos for i in V if len(g[i])==2)
        if len(pos)<4:
            assert l not in pos
    else:
        assert label in ("three plus one","star","diamond","complete")
        assert len(pos)==4


def masks():
    results=[]
    for a,b in product(range(64),range(16)):
        g=graph(a)
        pos={x for x in V if b>>x&1}
        name=classify(g,pos)
        if name in {"unused","no cut pair","small blocks"}:
            results.append([a,b,name,[],name])
            continue
        rotations=close(g,pos)
        end=classify(g,pos)
        check_case(g,pos,end)
        results.append([a,b,name,rotations,end])
    return results


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("no -O")
    r=masks()
    assert len(r)==1024 and len(set((v[0],v[1]) for v in r))==1024
    print(Counter(v[2] for v in r))
    print(Counter(v[4] for v in r))
    s=json.dumps(r,separators=(",",":"))+"\n"
    p=ROOT/"supports.json"
    if sys.argv[1:]==["--write"]:
        p.write_text(s,encoding="utf8",newline="\n")
    else:
        assert not sys.argv[1:] and s==p.read_text(encoding="utf8")
