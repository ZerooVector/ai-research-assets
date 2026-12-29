"""Sparse rational proof for larger matched networks."""
import json
from verify import F, ROOT, emit, prod, cost_pairs, pretty, log_bounds
from mesh_check import D, convert


def sparse(rec):
    g = rec["g"]
    x,p,q = convert(rec)
    n = len(x)
    y = [(1-D*D)/u for u in x]
    assert n == 2*rec["n"] and x==y[::-1] and x==sorted(set(x))
    assert min(x+p)>0 and p==q[::-1] and sum(p)==prod(x,p)==1
    a = [w*u for w,u in zip(p,x)]
    b = a[::-1]
    c = [w-v for w,v in zip(a,b)]
    T = [F(0)]*n
    r,f = [F(0)]*n,[F(0)]*n
    J = Z = F(0)
    h = 1+g
    for i in range(n-1,0,-1):
        J += c[i]
        Z += 2*h*a[i]-(1-D*D)*q[i]-(2*h-1+D*D)*p[i]
        dx = x[i]-x[i-1]
        r[i] = (Z-x[i]*J)/dx
        f[i-1] = J+r[i]
        assert min(f[i-1],r[i])>0
    for i in range(n):
        assert r[i]+f[i]+a[i] == b[i]+(r[i+1] if i+1<n else 0)+f[i-1]
        drift = r[i]*(x[i-1]-x[i])+(f[i]*(x[i+1]-x[i]) if i+1<n else 0)
        assert drift == p[i]*((x[i]-h)**2-g*g+D*D)
        T[i] = (r[i]+f[i])/p[i]+x[i]
    v = cost_pairs(zip(a,b))
    hcost = [2*z for z in cost_pairs(zip(f[:-1],r[1:]))]
    cost = [u+v0 for u,v0 in zip(v,hcost)]
    ref = [D*l for l in log_bounds((1+D)*(g+D)/((1-D)*(g-D)))]
    assert cost[0]-F(1,10**9) < rec["claim"] < cost[1]+F(1,10**9)
    return dict(g=g, n=2*n, d=D, sigma=pretty(*cost), U=pretty(*ref), hidden=pretty(*hcost),
                visible=pretty(*v), U_minus_sigma=pretty(ref[0]-cost[1],ref[1]-cost[0]),
                max_rate=pretty(max(T),max(T),4), solver_stop=rec["stop"])


def run(stem):
    raw = json.loads((ROOT/(stem+".json")).read_bytes(),parse_float=F)
    results, last = [], {}
    for rec in raw["cases"]:
        if "candidate" not in rec:
            continue
        r = sparse(rec)
        assert F(r["sigma"][1])<last.get(r["g"],100)
        last[r["g"]] = F(r["sigma"][0])
        print(r["g"],r["n"],r["sigma"],r["max_rate"],flush=True)
        results.append(r)
    emit(stem+"_bounds.json",results)


if __name__ == "__main__":
    run("deep")
