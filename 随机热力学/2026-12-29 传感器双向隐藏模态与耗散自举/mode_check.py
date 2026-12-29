"""Construct two-directional hidden modes with rational coefficients."""
import json
from math import isqrt

from verify import F, col, prod, inv, mm, trans, verify, emit, ROOT, log_bounds
from mesh_check import D, convert

S = F(4, 5)


def repaired(r):
    x, p, _ = convert(dict(n=2, candidate=r["candidate"][:4]))
    order = (2,3,1,0)
    c = [x[i] for i in order]
    p = [p[i] for i in order]
    q = [p[(i+2)%4]*c[(i+2)%4] for i in range(4)]
    e = r["eigen"]
    y = [p[i]+e*S/c[i]*p[2+i] for i in range(2)]
    l = F(isqrt(int((y[0]**2+y[1]**2)*10**36/2)), 10**18)
    m = [y[1]/l,-y[0]/l]
    n = m+[e*S/c[i]*m[i] for i in range(2)]
    b = m+[-n[2],-n[3]]
    delta, k, l, alpha, beta = r["candidate"][4:]
    g = r["g"]
    h = 1+g
    Z = [-l*u+alpha*v+beta*(x0-1) for u,v,x0 in zip(b,n,c)]
    w = prod(p,Z)+prod(q,b)
    Z = [u-w for u in Z]
    B = trans([col(4),c,n,b])
    R = trans([[-u for u in c],[2*h*(1-u)-S*S+delta*v for u,v in zip(c,n)],
               [-k*v for v in n], Z])
    T = mm(R, inv(B))
    P = [col(4,0) for _ in range(4)]
    for i in range(4):
        P[i][(i+2)%4] = c[i]
    assert prod(p,n) == prod(q,n) == 0
    return T,P,p,n


def run():
    for g in [F(477,200), F(12,5)]:
        w = g*g-D*D
        l,h = [x/2 for x in log_bounds((1+D)*(g+D)/((1-D)*(g-D)))]
        assert l/D-g/w > 0
        assert S**4*(h/D-g/w)**2+4*D**2*(1+g)*(g+D**2)/w**2 < 1
    raw = json.loads((ROOT/"mode_search.json").read_bytes(), parse_float=F)
    rows = []
    for index,r in enumerate(raw):
        T,P,p,n = repaired(r)
        c = verify([T,T],[P,P],[p,p],D,r["g"])
        c["index"] = index
        c["null_eigen_sign"] = r["eigen"]
        assert c["fwd"] == c["rev"] == [3,3]
        assert abs(F(c["sigma"][1])-r["cost"]) < F(1,10**8)
        print(index, r["g"], r["eigen"], c["U_minus_sigma"],flush=True)
        rows.append(c)
    assert [j for j,c in enumerate(rows) if F(c["U_minus_sigma"][0])>0] == [26,29,32,35]
    emit("mode_bounds.json", rows)


if __name__ == "__main__":
    run()
