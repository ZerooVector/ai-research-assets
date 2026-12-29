"""Use only the standard library to reconstruct and bound the costs of the meshes."""
import json
from decimal import Decimal, localcontext
from verify import F, prod, emit, verify, pretty, ROOT
from ladder import D, build


def rounded(x):
    return F(round(F(x)*10**13), 10**13)


def convert(record):
    z = list(map(F, record["candidate"]))
    n = record["n"]
    assert len(z) == 3*n-2
    x = [rounded(t) for t in z[:n]]
    y = [(1-D*D)/a for a in x]
    with localcontext() as ctx:
        ctx.prec = 50
        w = [rounded((Decimal(a.numerator)/a.denominator).exp()) for a in z[2*n-1:]]+[F(1)]
    w = [a/sum(w) for a in w]
    t = [D+rounded(v) for v in z[n:2*n-1]]+[D]
    delta = sum((a+b-2*(1-D*D)-(a-b)*c)*l for a, b, c, l in zip(x, y, t, w))/sum(
        (a-b)*l for a, b, l in zip(x, y, w))
    t = [a+delta for a in t]
    assert max(map(abs, t)) < 1
    p = [u*(1-v)/(2*b) for u, v, b in zip(w, t, y)][::-1]+[u*(1+v)/(2*a) for u, v, a in zip(w, t, x)]
    c = y[::-1]+x
    assert sum(p) == prod(p, c) == 1 and min(p) > 0
    return c, p, p[::-1]


def orig():
    z = 1-D*D
    x = [F(2, 5), F(31, 20), F(202, 125)]
    y = [z/a for a in x]
    def mass(v, m):
        l = (v[2]-1-m*(v[2]-v[1]))/(v[2]-v[0])
        return [l, m, 1-l-m]
    return x, mass(x, F(1, 8)), mass(y, F(31, 250))


def split(data, i, delta):
    x, p, q = data
    def repl(v, a, b):
        return v[:i]+[a, b]+v[i+1:]
    l, r = x[i]-delta, x[i]+delta
    return (repl(x, l, r), repl(p, p[i]/2, p[i]/2),
            repl(q, q[i]*l/(2*x[i]), q[i]*r/(2*x[i])))


def jump(data, g, i):
    _, flows = build(*data, D, g)
    x = data[0]
    loss = F(0)
    for a, j, t in [(x, i, flows[0]), ([(1-D*D)/u for u in x[::-1]], len(x)-1-i, flows[1])]:
        p, q = t[j-1]
        r, s = t[j]
        l, h = q*(a[j]-a[j-1]), r*(a[j+1]-a[j])
        if l*h > 0:
            loss += l*h/(l+h)*((p-q)/l-(r-s)/h)**2 * a[j]/x[i]
    return loss/2


def evaluate(data, g):
    model, _ = build(*data, D, g)
    e = verify(*model, D, g, direct=len(data[0])>4)
    assert e["fwd"] == [2, 2]
    return e


def run():
    records = []
    g = F(11, 5)
    a = orig()
    before = evaluate(a, g)
    assert before["U_minus_sigma"] == ["0.000002685088978", "0.000002685088979"]
    slope = jump(a, g, 1)
    assert slope > 0
    proof = dict(six=before, slope=slope, slope_interval=pretty(slope, slope, 19), samples=[])
    print("six", before["sigma"], "slope", float(slope), flush=True)
    for n in range(2, 11):
        delta = F(1, 10**n)
        test = evaluate(split(a, 1, delta), g)
        lo = F(before["sigma"][0])-F(test["sigma"][1])
        hi = F(before["sigma"][1])-F(test["sigma"][0])
        proof["samples"].append(dict(delta=delta, eight=test, saving=pretty(lo, hi), rate=pretty(lo/delta, hi/delta)))
        print(delta, float(lo), float(hi), flush=True)
    assert any(F(r["saving"][0]) > 0 for r in proof["samples"])
    emit("split.json", proof)
    raw = json.loads((ROOT/"mesh_search.json").read_bytes(), parse_float=F)
    for rec in raw["cases"]:
        data = convert(rec)
        c = evaluate(data, rec["g"])
        assert F(c["sigma"][0])-F(1, 10**10) < rec["claim"] < F(c["sigma"][1])+F(1, 10**10)
        print(rec["g"], sum(c["n"]), c["sigma"][1], c["U_minus_sigma"][0], flush=True)
        records.append(c)
    emit("mesh_bounds.json", records)


if __name__ == "__main__":
    run()
