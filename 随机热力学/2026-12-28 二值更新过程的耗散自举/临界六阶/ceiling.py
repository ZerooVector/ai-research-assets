"""A continuum upper certificate for the fixed resolved fast-mode problem.
All integrations on [-1,1] are rational with a positive bound on the tail.
"""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys

FILE = Path(__file__).with_suffix(".json")
K, L = Q(512, 729), Q(256, 81)
X = (0, 1)
U = (1, 0, -1)
ZER = Q(0)


def plus(*args):
    w = [ZER]*max(map(len, args))
    for arg in args:
        for j, v in enumerate(arg):
            w[j] += Q(v)
    return tuple(w)


def scale(v, p):
    return tuple(v*Q(z) for z in p)


def times(p, q):
    w = [ZER]*(len(p)+len(q)-1)
    for i, u in enumerate(p):
        for j, v in enumerate(q):
            w[i+j] += Q(u)*v
    return tuple(w)


def diff(p):
    return tuple(j*p[j] for j in range(1, len(p)))


def integ(p, add=0):
    return sum(v*Q(2, j+add+1) for j, v in enumerate(p) if (j+add)%2 == 0)


def legendre(c):
    low, cur = (1,), X
    ans = (c[0],)
    for i in range(1, 2*len(c)-1):
        low, cur = cur, plus(scale(Q(2*i+1, i+1), times(X, cur)),
                             scale(-Q(i, i+1), low))
        if (i+1)%2 == 0:
            ans = plus(ans, scale(c[(i+1)//2], cur))
    return ans


def exact(r, eta, constant, coef, terms=240):
    assert r > 0 and 0 <= eta < 1
    s = 9*r*eta
    p = legendre(coef)
    f = times(U, p)
    h = times(U, plus((r, 0, 1/r), scale(-2*r*s, p), scale(r*s*s, times(p, p))))
    a = plus(times(X, diff(h)), scale(-1, h), (-constant,))
    b = times(a, a)
    # Integral of b/(1-eta*x^2). Bound the geometric tail by
    # eta^terms/(1-eta)*integral(x^(2*terms)*b).
    part = sum(eta**j * integ(b, 2*j) for j in range(terms))
    tail = eta**terms/(1-eta)*integ(b, 2*terms)
    e0 = integ(times(diff(h), diff(h)))
    ef = integ(times(diff(f), diff(f)))
    lo = Q(3, 2)*(K*K/(16*L)*(e0+eta*part)+K*r*s*ef/2)
    hi = lo+Q(3, 2)*K*K/(16*L)*eta*tail
    assert hi >= lo > 0
    return lo, hi


def pair(lo, hi, n=11):
    q = 10**n
    a = lo*q//1
    b = -(-hi*q//1)
    assert 0 < b-a < 4
    return ["0."+str(u).zfill(n) for u in (a, b)]


TESTS = [
    ("simple", "1", "0", "0", ["0"]),
    ("degree6", "1.29145", ".87637", "-1.25754", [".03465546", ".02480289", ".00471891"]),
    ("degree12", "1.32667844", ".90764069", "-1.25855751",
     [".03379951", ".02474106", ".00617267", ".00212598", ".00078368", ".00024891"]),
    ("degree20", "1.3276450257", ".9084363133", "-1.2585990012",
     [".03378101129", ".02475621729", ".00623957349", ".00221780037",
      ".00089862408", ".00038901244", ".00017386775", ".00007773170", ".00003293095", ".00001123591"]),
]


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("no options or --write")
    data = {}
    previous = Q(1)
    for label, r, eta, constant, coef in TESTS:
        lo, hi = exact(Q(r), Q(eta), Q(constant), list(map(Q, coef)))
        assert hi < previous
        previous = lo
        data[label] = dict(r=r, eta=eta, constant=constant, legendre_even=coef,
                           terms=240, bound=pair(lo, hi))
        print(label, data[label]["bound"])
    assert hi < Q("0.053764492")
    gain = json.loads((FILE.parent/"large.json").read_bytes())["leading"]["gain"]
    assert Q(gain[1]) < lo and Q(gain[0]) > hi*Q("0.98845")
    assert hi-Q(gain[0]) < Q("0.000620755")
    if sys.argv[1:]:
        FILE.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8", newline="\n")
    assert data == json.loads(FILE.read_bytes())


if __name__ == "__main__":
    main()
