"""Rational checks for finite-parameter bounds and both kinds of silent letters."""
from itertools import product
from verify import F, col, diag, inv, mm, mv, prod, trans, emit, opposite, verify, pretty, edge_cost
from examples import d, a, b
from ladder import ladder
from return_check import divide, green
from resonance import construct


def scale(M, t):
    return [[t*v for v in row] for row in M]


def shift(M, t):
    return [[x+t*(i==j) for j,x in enumerate(row)] for i,row in enumerate(M)]


def matrix_checks(T,M,w,r,K):
    n = len(T)
    c = list(map(sum,M))
    Z = scale(green(T,F(1,K)-r),F(1,K*K))
    D = green(T,4)
    B = scale(green(T,4-r),4)
    q = 1-F(1,4*K)
    I = diag(col(n))
    A = inv(shift(scale(B,-q),1))
    f = 4+r-F(1,K)
    G = inv(shift(scale(D,-f),1))
    assert A == shift(scale(Z,4*q*K*K),1)
    assert G == shift(scale(Z,f*K*K),1)
    assert mm(A,B)==scale(Z,4*K*K)
    assert mm(G,D)==scale(Z,K*K)
    assert max(mv(B,c))<=4 and max(mv(D,c))<=1 and max(map(sum,B))<=2
    assert all(B[i][j]>=4*D[i][j]>=0 for i,j in product(range(n),repeat=2))
    assert min(min(row) for row in Z)>=0
    # Bound the total contribution of paths passing through each short segment.
    # The left and right end sums are computed independently.
    left = mv(trans(G),w)
    assert max(v/p for v,p in zip(left,w,strict=True))>=1
    # The two constants used in the marked expansion are checked by caller.
    return Z,B,D,A,G


def marked(T,M,w,D,Z,G,s,K,r):
    n = len(w[s])
    p = w[s]
    c = list(map(sum,M[s]))
    alpha = mv(trans(M[1-s]),w[1-s])
    cd = [x/y for x,y in zip(alpha,p,strict=True)]
    q = 4+r-F(1,K)
    revD = opposite(D,p,p)
    revG = opposite(G,p,p)
    i = mv(revG,mv(revD,cd))
    o = mv(G,mv(D,c))
    # Sum over paths with exactly zero internal marks, at least one,
    # and each possible marked occurrence of an internal short segment.
    first = prod(alpha,mv(D,c))
    any_marks = q*prod(alpha,mv(D,o))
    last = q*prod([x*y for x,y in zip(i,p)],mv(D,c))
    assert first+any_marks==K*K*prod(alpha,mv(Z,c)) and last==any_marks
    internal = q*q*prod([x*y for x,y in zip(i,p)],mv(D,o))
    # Number of internal segments is (number of marks - 1)_+.
    assert internal+any_marks == q*K**4*prod(alpha,mv(Z,mv(Z,c)))
    costs = []
    for kind in range(4):
        pairs = []
        for x,y in product(range(n),repeat=2):
            lhs = [alpha[x]*D[x][y]*c[y],4*alpha[x]*D[x][y],
                   4*p[x]*D[x][y]*c[y],4*p[x]*D[x][y]][kind]
            rhs = [alpha[y]*D[y][x]*c[x],4*p[y]*D[y][x]*c[x],
                   4*alpha[y]*D[y][x],4*p[y]*D[y][x]][kind]
            pairs.append((lhs,rhs))
        assert sum(x for x,y in pairs)==sum(y for x,y in pairs)<=1
        lo,hi = map(sum,zip(*(edge_cost(x,y) for x,y in pairs)))
        # Symmetrized two-way KL divided by 2, using conditional frequencies.
        costs.append(pretty(lo/2,hi/2))
    return costs


def products(Ms,K):
    B,P,A = Ms
    for length in range(5):
        for seq in product([B,P],repeat=length):
            z = A
            for m in seq:
                z = mm(m,z)
            assert max(row[i] for i,row in enumerate(z))<=4*K
            yield 1


def run(tag,model,g,r,omega,ks):
    T,M,w = model
    report = verify(T,M,w,d,g)
    zh = {K:scale([[F(1,K)+omega,g+d],[g-d,F(1,K)+omega]],
                  1/(1+2*omega*K)) for K in ks}
    mh = [[F(0),a],[b,F(0)]]
    yh = {K:scale(mm(mm(mh,zh[K]),mh),1/(a*b)) for K in ks}
    total = cross = 0
    data = []
    z = {}
    for s in range(2):
        P = scale(mm(M[s],M[1-s]),1/(a*b))
        for K in ks:
            assert K*omega<=1
            Z,B,D,A,G = matrix_checks(T[s],M[s],w[s],r,K)
            z[s,K] = Z
            costs = marked(T,M,w,D,Z,G,s,K,r)
            if K==ks[0]:
                data.append(costs)
            else:
                assert costs==data[-1]
            total += sum(products((B,P,A),K))
            assert all(F(c[1])<=2*F(report["sigma"][0]) for c in costs)
    for s in range(2):
        y = {K:scale(mm(mm(M[s],z[1-s,K]),M[1-s]),1/(a*b)) for K in ks}
        # All length-three words, including every position of adjacent equal letters.
        for seq in product(product((0,1),ks),repeat=3):
            col1, col2 = col(len(T[s])),col(2)
            for side,K in reversed(seq):
                col1 = mv(y[K] if side else z[s,K],col1)
                col2 = mv(yh[K] if side else zh[K],col2)
            assert prod(w[s],col1)==sum(col2)/2
            cross += 1
    return dict(name=tag,levels=ks,record=report,marked_costs=data,
                diagonal_tests=total,words=cross)


def main():
    v = F(1,10**10)
    g = d*(1+v*v)/(1-v*v)
    omega = 2*d*v/(1-v*v)
    eps = g-d
    r = 1+g-omega
    assert omega**2==g*g-d*d
    u = [eps/100,eps/50]
    z = [u[1],-u[0]]
    model,_ = construct(u,z,F(3,20),3+g,g)
    samples = [("resonance",model),("resonance_split",divide(*model))]
    for weights in ([25],[5,30],[4,18,250]):
        model,_ = ladder(d,g,[F(1)]+[F(1,h) for h in weights])
        samples.append(("ladder_"+"_".join(map(str,weights)),model))
    tests = [run(tag,model,g,r,omega,[2,100,10**5,10**9]) for tag,model in samples]
    return dict(v=v,d=d,g=g,r=r,omega=omega,samples=tests,
                diagonal_tests=sum(t["diagonal_tests"] for t in tests),
                words=sum(t["words"] for t in tests))


if __name__=="__main__":
    data = main()
    print(data["words"],data["diagonal_tests"])
    emit("budget_check.json",data)
