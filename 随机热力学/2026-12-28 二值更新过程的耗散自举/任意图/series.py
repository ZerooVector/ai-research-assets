"""Noncommuting formal series for the two-speed split, exact integer matrices."""
from pathlib import Path
from collections import defaultdict
from itertools import product
import sys
import json

ROOT = Path(__file__).resolve().parent
CAP = 16


def plus(*terms):
    v = defaultdict(int)
    for t in terms:
        for (k, word), a in t.items():
            if k <= CAP:
                v[k, word] += a
    return {k: a for k, a in v.items() if a}


def times(*terms):
    x = {(0, ""): 1}
    for t in terms:
        joined = defaultdict(int)
        for (k, w), coeff in x.items():
            for (m, v), a in t.items():
                if k+m <= CAP:
                    joined[k+m, w+v] += coeff*a
        x = plus(joined)
    return x


def mono(k=0, w="", a=1):
    return {(k, w): a}


def transpose(v):
    return {(k, w[::-1].swapcase()): a for (k, w), a in v.items()}


def rowstep(z, slow):
    r, h = slow, mono(0, "g")
    a = times(mono(4), plus(mono(0, "I"), times(z[0], r, mono(a=-1)), times(h, z[1])))
    b = times(mono(2), plus(mono(5, "D", -1), times(z[1], r, mono(a=-1)), times(h, z[0])))
    # g commutes with all other symbols.
    def group(v):
        return plus(*(mono(k, "g"*w.count("g")+w.replace("g", ""), a)
                      for (k, w), a in v.items()))
    return [group(a), group(b)]


def canonical(t):
    return plus(*(mono(k, "g"*w.lower().count("g")+w.replace("G", "").replace("g", ""), a)
                  for (k, w), a in t.items()))


def power(t, low=0, high=11):
    return {k: v for k, v in t.items() if low <= k[0] <= high}


def display(t):
    return [[k, w, a] for (k, w), a in sorted(t.items())]


def check(u, v):
    assert u == v, (display(u), display(v))


def formal(r, q):
    z, x = [{}, {}], [{}, {}]
    for _ in range(CAP//2+2):
        z, x = rowstep(z, r), rowstep(x, q)
    assert z == rowstep(z, r) and x == rowstep(x, q)
    u = list(map(transpose, x))
    az = canonical(plus(times(mono(0, "i", -1), z[0]), times(mono(5, "d"), z[1])))
    uz = canonical(plus(times(u[0], z[0]), times(u[1], z[1])))
    return dict(Z1=z[0], Z2=z[1], U1=canonical(u[0]), U2=canonical(u[1]), minus_AZ=az, UZ=uz)


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B series.py [--write]")
    # s denotes S. Matrix-valued factors keep their order even when transposed.
    t = formal(mono(0, "s"), mono(0, "S"))
    check(power(t["Z1"]), plus(mono(4, "I"), mono(8, "Is", -1),
                              mono(10, "ggI"), mono(11, "gD", -1)))
    check(power(t["Z2"], 0, 7), plus(mono(6, "gI"), mono(7, "D", -1)))
    check(power(t["U1"]), plus(mono(4, "i"), mono(8, "si", -1),
                              mono(10, "ggi"), mono(11, "gd", -1)))
    check(power(t["U2"], 0, 7), plus(mono(6, "gi"), mono(7, "d", -1)))
    check(power(t["minus_AZ"]), plus(mono(4, "iI", -1), mono(8, "iIs"),
                                    mono(10, "ggiI", -1), mono(11, "giD"), mono(11, "gdI")))
    check(power(t["UZ"]), mono(8, "iI"))
    check(power(t["minus_AZ"], 12, 12), plus(mono(12, "iIss", -1), mono(12, "dD", -1), mono(12, "ggiIs")))
    check(power(t["UZ"], 12, 12), plus(mono(12, "siI", -1), mono(12, "iIs", -1), mono(12, "ggiI")))
    out = {name: display(value) for name, value in t.items()}
    # Search all integer exponent triples in a small box, allowing a base t^p,
    # auxiliary t^q and weak coupling t^r. The first mixed exponent is p+q+r.
    triples = []
    for p, q, r in product(range(1, 13), repeat=3):
        mixed = p+q+r
        if q < p and mixed < min(3*p, q+2*r, 2*p+2*q):
            triples.append([p, q, r, mixed])
    out["separated"] = sorted(triples, key=lambda t: (t[-1], t))
    assert out["separated"][0] == [4, 2, 5, 11]
    path = ROOT/"series.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(out, indent=2)+"\n", encoding="utf8", newline="\n")
    assert json.loads(path.read_bytes()) == out
    print("8 formal series checks passed, exponent triples:", len(triples))


if __name__ == "__main__":
    main()
