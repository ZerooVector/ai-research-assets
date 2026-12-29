"""Construct and prove two distinct eight-state tests for the reduction."""
from verify import F, col, diag, trans, mm, inv, exact_sample, emit, mv, log_bounds

d, g = F(3, 5), F(12, 5)
h, s2 = 1+g, 1-d*d
a, b = 1-d, 1+d


def split(rho=(F(1, 3), F(1, 4))):
    # Preserve outgoing group rates in forward time on 0, in reverse time on 1.
    P, T = [], []
    for sign in range(2):
        c = (a, b) if sign == 0 else (b, a)
        p, t = [col(4, 0) for i in range(4)], [col(4, 0) for i in range(4)]
        for i in range(4):
            side = i//2
            x = c[side]
            bias = F(1, 8)
            e = (-1)**i
            for j in range(4):
                if j//2 == side:
                    f = (-1)**j
                    p[i][j] = x*(1+(f if side == 0 else e)*bias+e*f*rho[side])/2
                else:
                    t[i][j] = (h-x)/2
            t[i][i ^ 1] = 1+e*((2-x) if side == 0 else -x)*bias/2
            t[i][i] = -sum(p[i])-sum(t[i])
        P.append(p)
        T.append(t)
    return T, P, [col(4, F(1, 4))]*2


def paired():
    # Four distinct visible rates in each sign, a nonzero null mode in each direction.
    x = [a-F(1, 100), a+F(1, 100), b-F(1, 100), b+F(1, 100)]
    y = [s2/u for u in x]
    p = col(4, F(1, 4))
    t = (2-y[2]-y[3])/(y[0]+y[1]-y[2]-y[3])
    q = [t/2, t/2, (1-t)/2, (1-t)/2]
    r = [u*v for u, v in zip(q, y)]
    v = (r[0]-r[1]+r[2]-r[3])/(r[0]+r[1]-r[2]-r[3])
    n = [1-v, -1-v, 1+v, -1+v]
    z = [1, -1, -1, 1]
    T = []
    for c, null, w, incoming in (
            (x, n, p, r), (y, [u*b0 for u, b0 in zip(y, n)], q, [u*v for u, v in zip(p, x)])):
        damp = h+2
        k = sum((damp*f-e)*l for l, f, e in zip(z, w, incoming))
        out = [[-u for u in c], [2*h-s2-2*h*u+t0/20 for u, t0 in zip(c, null)],
               [-damp*u for u in null], [-damp*u+k+(t0-1)/15 for u, t0 in zip(z, c)]]
        T.append(mm(trans(out), inv(trans([col(4), c, null, z]))))
    return T, [diag(x), diag(y)], [p, q]


def reference():
    c = [[a, b], [b, a]]
    return [[[-h, h-x], [h-y, -h]] for x, y in c], [diag(x) for x in c], [col(2, F(1, 2))]*2


def verify_split():
    T, P, w = split()
    L = [[1, 0], [1, 0], [0, 1], [0, 1]]
    K = [[F(v, 2) for v in row] for row in trans(L)]
    t, p, z = reference()
    for i in range(2):
        assert mm(mm(K, T[i]), L) == t[i]
        assert mm(mm(K, P[i]), L) == p[i]
        assert mv(trans(L), w[i]) == z[i]
        D = mm(P[i], P[1-i])
        for j, rho in enumerate([F(1, 3), F(1, 4)]):
            u = j*2
            assert D[u][u]+D[u+1][u+1] == s2*(1+rho*rho)
            assert D[u][u]*D[u+1][u+1]-D[u][u+1]*D[u+1][u] == s2**2*rho**2
    W = g*g-d*d
    A = [r/2 for r in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    m = [s2*(r/d-g/W) for r in A]
    assert 0 < m[0] <= m[1] and m[1]**2+4*d*d*h*(g+d*d)/W**2 < 1


def run():
    verify_split()
    rec = []
    for key, f in [('four', reference), ('split', split), ('paired', paired)]:
        test = exact_sample(key, *f(), d, g)
        c = test['checks']
        n = 2 if key == "four" else 3
        assert c["fwd"] == [n, n] and c["rev"] == [n, n]
        print(key, c)
        rec.append(test)
    emit("networks.json", rec)


if __name__ == "__main__":
    run()
