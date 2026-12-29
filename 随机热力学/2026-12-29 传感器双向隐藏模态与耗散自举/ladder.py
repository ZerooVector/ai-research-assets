"""Rational paired networks and full-law checks near pole collision."""
from verify import F, col, diag, prod, mv, verify, emit

D = F(3, 5)


def build(x, p, q, d, g):
    s2 = 1-d*d
    y = [s2/u for u in x]
    n = len(x)
    assert n >= 2 and x == sorted(x) and len(set(x)) == n
    assert sum(p) == sum(q) == prod(p, x) == prod(q, y) == 1
    assert min(x+p+q) > 0
    T, flows = [], []
    for c, w, z, v in ((x, p, y, q), (y[::-1], q[::-1], x[::-1], p[::-1])):
        h = [col(n, 0) for _ in range(n)]
        J = Z = F(0)
        book = []
        for i in range(n-1, -1, -1):
            u = c[i]
            j = w[i]*u-v[i]*z[i]
            J += j
            Z += j*u-w[i]*((1+d-u)**2-2*(g-d)*(u-1))
            if i:
                l = c[i-1]
                f, r = (Z-l*J)/(u-l), (Z-u*J)/(u-l)
                assert (f > 0 and r > 0) or (f == r == 0), (i, float(f), float(r))
                h[i-1][i], h[i][i-1] = f/w[i-1], r/w[i]
                book.append((f, r))
        assert J == Z == 0
        for i, row in enumerate(h):
            row[i] = -c[i]-sum(row)
        assert mv(h, c) == [2*(1+g)*(1-u)-s2 for u in c]
        T.append(h if not T else [row[::-1] for row in h[::-1]])
        flows.append(book[::-1])
    return (T, [diag(x), diag(y)], [p, q]), flows


def symmetric(high, weights, d, g):
    s2 = 1-d*d
    low = [s2/u for u in high]
    w = [a/sum(weights) for a in weights]
    ph = (1-prod(w, low))/(prod(w, high)-prod(w, low))
    p = [(1-ph)*a for a in reversed(w)]+[ph*a for a in w]
    x = low[::-1]+high
    return build(x, p, p[::-1], d, g)


def ladder(d, g, weights, scale=F(1, 128)):
    assert weights[0] == 1 and min(weights) > 0
    high = [1+d-d*scale*y/x for x, y in zip(weights, weights[1:])]+[1+d]
    return symmetric(high, weights, d, g)


def run():
    # w_j are exact test masses, not floating log approximations used as identities.
    schedule = [
        (12, [[25], [5, 30], [4, 18, 250]]),
        (50, [[100], [6, 110], [4, 18, 480]]),
        (200, [[450], [7, 460], [4, 20, 640]]),
        (1200, [[2750], [8, 2760], [4, 25, 2800]]),
    ]
    rows = []
    for e, sets in schedule:
        g = D+F(1, 10**e)
        for den in sets:
            w = [F(1)]+[F(1, i) for i in den]
            model, flows = ladder(D, g, w)
            result = verify(*model, D, g)
            assert result["fwd"] == [2, 2]
            del result["g"]
            result["g_minus_d"] = "10^(-%s)" % e
            result.update(weights=w, scale=F(1, 128))
            print(e, sum(result["n"]), result["sigma"], result["U"], flush=True)
            rows.append(result)
    emit("ladder.json", rows)


if __name__ == "__main__":
    run()
