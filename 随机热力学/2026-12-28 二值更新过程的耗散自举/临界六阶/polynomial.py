"""Exact polynomial check of the local entropy expansion in 双向模态.md."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product


def add(*args):
    z = defaultdict(Q)
    for v in args:
        for m, c in v.items():
            z[m] += c
    return {m: w for m, w in z.items() if w}


def mul(*args):
    z = defaultdict(Q)
    for terms in product(*(arg.items() for arg in args)):
        m, c = "", Q(1)
        for u, v in terms:
            m += u
            c *= v
        z["".join(sorted(m))] += c
    return {m: w for m, w in z.items() if w}


def k(n):
    return {"": Q(n)}


one, minus, half = k(1), k(-1), k(Q(1, 2))
x, G, K, D, U, V = ({s: Q(1)} for s in "xgkduv")
m = add(one, G)
m2 = mul(m, m)
m3 = mul(m2, m)
m4 = mul(m2, m2)
M4 = k(Q(4, 3))


def conv(t, s):
    return [add(*(mul(t[j], s[r-j]) for j in range(r+1)
                  if j < len(t) and r-j < len(s))) for r in range(7)]


def lg(a):
    assert a[0] == one
    u = [{}]+a[1:]
    t, z = [one], [{} for _ in range(7)]
    for r in range(1, 7):
        t = conv(t, u)
        z = [add(v, mul(k(Q((-1)**(r+1), r)), w)) for v, w in zip(z, t)]
    return z


def diff(t, s):
    return [add(a, mul(minus, b)) for a, b in zip(t, s)]


def at_point(p, g):
    return add(*({a.replace("g", ""): v*g**a.count("g")} for a, v in p.items()))


def expansion():
    b = [one, mul(minus, G, x), mul(half, add(K, mul(minus, D)))]
    c = [one, mul(G, x), mul(half, add(K, D))]
    Ab = [one, mul(minus, m, x), mul(half, add(U, mul(minus, V)))]
    Ac = [one, mul(m, x), mul(half, add(U, V))]
    value = conv(diff(conv(b, Ac), conv(c, Ab)), diff(lg(Ac), lg(Ab)))
    assert value[:2] == [{}, {}]
    assert value[2] == mul(k(4), m, x, x)
    assert value[3] == add(mul(k(-2), m, x, D), mul(k(2), add(one, m), x, V))
    assert value[4] == add(mul(V, V), mul(minus, D, V),
                           mul(M4, m3, x, x, x, x),
                           mul(k(2), m2, x, x, add(K, mul(minus, U))))
    assert at_point(value[5], Q(1, 3)) == add(
        mul(k(Q(-128, 81)), x, x, x, D), mul(k(Q(416, 81)), x, x, x, V),
        mul(k(Q(8, 3)), x, V, add(K, mul(minus, U))))
    assert Q(416, 81)-Q(8, 3)*Q(16, 9) == Q(32, 81)
    assert Q(32, 81)*Q(16, 9) == Q(512, 729)
    assert at_point(add(mul(M4, m3), mul(minus, m4)), Q(1, 3)) == {}
    assert Q(4, 3)**3/9 == Q(64, 243)
    print("Polynomial expansion through degree five and both critical constants verified.")


def radical():
    V0 = Q(5, 18), Q(11, 36)
    x0 = -Q(2, 3), Q(5, 6)
    v, w = V0
    y, z = (s*t for s, t in zip(V0, x0))
    # A has diagonal (22, 10) and off-diagonal -2.
    assert (22-16)**2+2**2 == 4*10 == (10-16)**2+2**2
    assert 22+10 == 2*16
    product_times_root10 = v*(3*y-z)+w*(-y-3*z)
    product = y*v+z*w
    assert product_times_root10 == -Q(6250, 15552)
    assert product_times_root10**2 > 10*product**2
    energy = (10*v*v+4*v*w+22*w*w)/(22*10-4)
    assert energy == Q(2051, 139968)
    assert -Q(512, 729)*product_times_root10/10 == Q(5000, 177147)
    assert Q(256, 81)*energy == Q(8204, 177147)
    assert 10*5000**2 > (8204+177147*Q(376, 10935))**2
    print("Radical example beats the unlimited one-sided coefficient.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Disable Python optimizations.")
    expansion()
    radical()
