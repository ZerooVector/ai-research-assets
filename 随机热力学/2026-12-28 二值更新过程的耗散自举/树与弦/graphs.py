"""Exhaustive small support check. No graph library is needed."""
from pathlib import Path
from collections import Counter
from itertools import combinations, permutations, product
import json
import sys

root = Path(__file__).resolve().parent


def verify(n, edges):
    vertices = range(n)
    adj = [set() for _ in vertices]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)

    def connected(A):
        if not A:
            return False
        seen = {min(A)}
        stack = list(seen)
        while stack:
            for y in adj[stack.pop()] & A - seen:
                seen.add(y)
                stack.append(y)
        return seen == A

    def valid(order):
        left = set(order)
        for i in order:
            left.remove(i)
            if any(j not in adj[k] for j, k in combinations(left & adj[i], 2)):
                return False
        return True

    def find_order(cuts):
        left = set(vertices)
        seq = []
        while left:
            for i in sorted(left-cuts or left):
                if all(j in adj[k] for j, k in combinations(left & adj[i], 2)):
                    left.remove(i)
                    seq.append(i)
                    break
            else:
                return None
        return tuple(seq)

    full = set(vertices)
    if not connected(full):
        return Counter()
    total = Counter(connected=1)
    peo = find_order(full)
    if n <= 5:
        orders = [o for o in permutations(vertices) if valid(o)]
        assert bool(peo) == bool(orders)
    if not peo:
        return total
    total["chordal"] += 1
    tree = len(edges) == n-1
    total["trees"] += int(tree)

    def distances(i):
        d = [0 if i == j else n for j in vertices]
        for _ in vertices:
            for a, b in edges:
                d[a] = min(d[a], 1+d[b])
                d[b] = min(d[b], 1+d[a])
        return d

    D = [distances(i) for i in vertices]
    S = [[(2*i+j+2)*(2*j+i+2) if j in adj[i] else
          (-3000-i if j == i else 0) for j in vertices] for i in vertices]
    for size in range(1, n+1):
        for cut in combinations(vertices, size):
            cuts = set(cut)
            order = find_order(cuts)
            if n <= 5:
                assert bool(order) == any(set(o[-size:]) == cuts for o in orders)
            if tree:
                assert bool(order) == connected(cuts)
            if not order:
                continue
            assert valid(order) and set(order[-size:]) == cuts and connected(cuts)
            total["legal_exit_sets"] += 1
            total["trees_legal_exit_sets"] += int(tree)
            K = [[0]*n for _ in vertices]
            for k, i in enumerate(order):
                for j in adj[i]:
                    if order.index(j) > k:
                        K[i][j] = S[i][j] << (n-k-1)
                        K[j][i] = -K[i][j]
                if i not in cuts:
                    assert all(K[i][j] > 0 for j in adj[i] & cuts)
            for i, j in combinations(vertices, 2):
                if D[i][j] != 2:
                    continue
                total["directed_wedges"] += len(adj[i] & adj[j])*2
                for k in adj[i] & adj[j]:
                    assert K[i][k]*S[k][j]-S[i][k]*K[k][j] > 0
    # Check both Q and both signs independently of weights in the ordering.
    # Integer matrix coefficients use u=1/2, xi=+-1/2; multiply by 4.
    for l in vertices:
        for i, j in permutations(adj[l], 2):
            total["ordered_paths"] += 1
            V = [2*int(k == i)+int(k == j) for k in vertices]
            W = [S[j][k] if k in adj[j]-{l, i} else 0 for k in vertices]
            for k in adj[j]-{l, i}:
                assert D[l][k] <= 2
            for a, b in combinations(vertices, 2):
                if D[a][b] < 3:
                    continue
                for (r, c), sign in product([(i, j), (j, i)], [-1, 1]):
                    def entry(a, b):
                        return (V[a]*sum(V[k]*S[k][b] for k in vertices)
                                -2*((a == i)*S[j][b]-S[a][i]*(b == j))
                                +sign*((a == r)*S[c][b]-S[a][r]*(b == c))
                                +V[a]*W[b]+W[a]*V[b])
                    p, q = entry(a, b), entry(b, a)
                    assert (p == q == 0) or (p > 0 and q > 0)
                    total["far_pairs"] += 1
                    if p != q:
                        total["asymmetric_pairs"] += 1
                        assert D[a][b] == 3
                        assert max(p, q) <= 2*min(p, q)
    return total


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B graphs.py [--write]")
    results = {}
    for n in range(2, 7):
        possible = list(combinations(range(n), 2))
        c = Counter(labelled=2**len(possible))
        for mask in range(c["labelled"]):
            c.update(verify(n, [e for i, e in enumerate(possible) if mask >> i & 1]))
        assert c["trees"] == n**(n-2)
        results[str(n)] = dict(sorted(c.items()))
        print(n, results[str(n)], flush=True)
    path = root/"graphs.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(results, indent=2)+"\n", encoding="utf8", newline="\n")
    assert results == json.loads(path.read_bytes())


if __name__ == "__main__":
    main()
