"""Exact continuous boxes for the all-network minimum. Standard library only."""
from fractions import Fraction as Q
from math import comb
from hashlib import sha256
from pathlib import Path
import json
import sys


def polynomial(s, w, t, n=3):
    y = 1-s*s
    u = s+t
    k = y+u*u
    h = 1-y*w*w
    j = 2*w+(1+y)*w*w
    e = w*(1+y*w)
    p = w*(1+w)
    b = w*w*(1+Q(2, 3)*y*w)
    a = w**3*(Q(4, 3)+(1+y)*w+Q(2, 3)*y*w*w)
    if n == -1:
        f, r = Q(1)/(1+s), h*(1+s)-s*s*w*e
    elif n == 0:
        f, r = Q(1), h*(1+s*s)-s*s*w*e
    else:
        f = sum(Q(2, (2*i+1)*(2*i+3))*y**i for i in range(n))
        r = h*(1+s*s*sum(y**i*Q(1, 2*i+1) for i in range(n)))-s*s*w*e
    m = 2+(1+y)*w+s*u*p
    z = f*(h*h+(1-s)*t*h*(m-s*t*p-Q(5, 4)*h))
    z += -j*j*y-2*j*u*e*s+b*h*s*s-a*u*u*s*s+2*b*t*s*m-(b*t*s)**2
    val = r*z-j*j*(f*y*h+b*(s*s*k+2*y*t*s))
    return (1+s)*val if n <= 0 else val


def weights(degree):
    """Rows turn values at i/degree into Bernstein coefficients on [0,1]."""
    # Inverse Bernstein-Vandermonde, via integer nodes and exact fractions.
    n = degree+1
    mat = [[Q(comb(degree, j)*i**j*(degree-i)**(degree-j), degree**degree)
            for j in range(n)] + [Q(int(i == j)) for j in range(n)] for i in range(n)]
    for i in range(n):
        pivot = mat[i][i]
        assert pivot
        mat[i] = [a/pivot for a in mat[i]]
        for j in range(n):
            if i != j and mat[j][i]:
                v = mat[j][i]
                mat[j] = [a-v*b for a, b in zip(mat[j], mat[i])]
    return [row[n:] for row in mat]


def transform(data, weights_):
    return [[sum(a*b for a, b in zip(col, row) if b) for col in zip(*data)]
            for row in weights_]


def certificate(s0, w1, n):
    ns, nw = (11 if n <= 0 else 4*n+5), 9
    ws, ww = weights(ns), weights(nw)
    samples = []
    for i in range(ns+1):
        s = s0+(1-s0)*Q(i, ns)
        rows = []
        for j in range(nw+1):
            w = w1*Q(j, nw)
            a, b, c = (polynomial(s, w, t, n) for t in (0, Q(1, 2), 1))
            rows.append([a, 2*b-(a+c)/2, c])
        samples.append([x for row in transform(rows, ww) for x in row])
    return transform(samples, ws)

# Power coefficients in w are obtained from Bernstein coefficients on [0,1].
# Only the linear change w -> w_max*w involves the quadratic field.
def pair_mul(z, a, b):
    u, v = z
    return u*a+2*v*b, v*a+u*b


def pair_sign(z):
    a, b = z
    if a*b >= 0:
        return int(a+b > 0)-int(a+b < 0)
    c = a*a-2*b*b
    assert c
    return 1 if c*a > 0 else -1


def coeffs(n, s0, pair):
    C = certificate(s0, Q(1), n)
    out = {}
    for i, row in enumerate(C):
        for k in range(3):
            c = row[k::3]
            p = [(Q(1), Q(0))]
            for u in range(9):
                p.append(pair_mul(p[-1], *pair))
            for j in range(10):
                a, b = Q(0), Q(0)
                for m in range(j+1):
                    v = comb(j, m)*sum((-1)**(m-l)*comb(m, l)*c[l] for l in range(m+1))
                    a += v*p[m][0]
                    b += v*p[m][1]
                out[i, j, k] = a, b
    return out


RADICAL = (Q(-1, 7), Q(2, 7))
BOXES = (
    (-1, Q(0), RADICAL),
    (0, Q(0), RADICAL),
    (3, Q(1, 3), (Q(4, 15), Q(0))),
    (3, Q(2, 5), (Q(10, 37), Q(0))),
    (3, Q(3, 5), (Q(2, 7), Q(0))),
    (3, Q(7, 10), (Q(10, 33), Q(0))),
    (3, Q(4, 5), (Q(10, 31), Q(0))),
    (5, Q(4, 5), (Q(250, 773), Q(0))),
    (3, Q(9, 10), (Q(1, 3), Q(0))),
)


def digest(items):
    msg = "".join(f"{i} {j} {k} {a} {b}\n" for (i, j, k), (a, b) in sorted(items.items()))
    return sha256(msg.encode("ascii")).hexdigest()


def summarize(box):
    n, lo, pair = box
    c = coeffs(*box)
    zero = sorted([list(p) for p in c if pair_sign(c[p]) == 0])
    assert zero == ([[0, 9, 0], [1, 9, 0]] if n <= 0 else [])
    assert all(pair_sign(z) >= 0 for z in c.values())
    minpos = []
    for k in range(3):
        key = None
        for p in c:
            if p[2] != k or not pair_sign(c[p]):
                continue
            if key is None or pair_sign([x-y for x, y in zip(c[p], c[key])]) < 0:
                key = p
        minpos.append(dict(index=list(key), a_b=list(map(str, c[key]))))
    return dict(case=n, s_min=str(lo), w_max=list(map(str, pair)),
                degrees=[max(i for i, _, _ in c), 9, 2], count=len(c),
                zeros=zero, positive_minimum_by_t=minpos, sha256=digest(c))


def negative_checks():
    # Failed parameter choices of the estimates. Keep the precise violating coefficient.
    out = []
    for n, s0, g in [(3, Q(19, 20), Q(29, 10)), (3, Q(1, 4), Q(19, 5)),
                     (6, Q(4, 5), Q(3091, 1000))]:
        c = coeffs(n, s0, (1/g, 0))
        v, p = min((a, p) for p, (a, b) in c.items())
        assert v < 0 and p[0] in (0, 4*n+5) and p[1] == 9 and p[2] in (0, 2)
        out.append(dict(terms=n, s_min=str(s0), g_min=str(g), index=list(p), value=str(v)))
    return out


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("Run without -O, optionally pass --write.")
    rows = list(map(summarize, BOXES))
    data = dict(boxes=rows, checked=sum(row["count"] for row in rows),
                failed_estimates=negative_checks())
    path = Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert data == json.loads(path.read_bytes())
    print("Global proof:", data["checked"], "exact coefficients, 3 failed estimates checked.")


if __name__ == "__main__":
    main()
