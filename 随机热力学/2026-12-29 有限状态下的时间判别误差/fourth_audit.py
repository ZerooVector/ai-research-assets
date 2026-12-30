"""Check the fourth coefficient from the direct signed path series.
Only rational arithmetic is needed. Derivatives are generated independently
of the closed formula from the e^(-sum wait) factor of each word.
"""
from itertools import product
from math import factorial
from arith import ROOT,F,emit,shown
from fourth import anchor,features
import json


def plus(a,b):
    return [x+y for x,y in zip(a,b)]


def mul(a,b):
    return [sum(a[j]*b[k-j] for j in range(k+1)) for k in range(5)]


def sc(a,x):
    return [v*x for v in a]


def inv(a):
    u = [1/a[0]]
    for r in range(1,5):
        u.append(-sum(a[k]*u[r-k] for k in range(1,r+1))/a[0])
    return u


def poly(a=0,b=0):
    return [F(a),F(b),F(0),F(0),F(0)]


def derivative(t):
    return [k*x for k,x in enumerate(t) if k]+[F(0)]


def atanh_jet(a,v):
    # a is the tanh of each edge half-entropy. The constant v is a formal
    # parameter. The derivative of atanh determines all other coefficients.
    d = mul(derivative(a),inv(plus(poly(1),sc(mul(a,a),-1))))
    return [v]+[d[i]/(i+1) for i in range(4)]


def scatter(es,w,y,p,b,u,v):
    d = u+v*(1-u*u)
    lam = d*(1-u*u)/(2*u)
    avg = poly(1)
    def budget():
        out = sc(avg,-v)
        for r,t in zip(w,y):
            edge = plus(avg,poly(0,-lam*t))
            out = plus(out,sc(atanh_jet(sc(inv(edge),u),v),r))
        return out
    # Solve average t = v times average normalized coth(t).
    for j in (1,2,3):
        avg[j] += budget()[j]/(v+u/(1-u*u))
    assert not any(budget()[:4])
    J = sc(inv(avg),u)
    assert not J[1]
    rows = [[] for _ in p]
    for (i,j),r,t in zip(es,w,y):
        rho = sc(plus(avg,poly(0,-lam*t)),1/u)
        for l,k,s in [(i,j,1),(j,i,-1)]:
            f = sc(mul(J,plus(rho,poly(s))),r/2)
            m = poly(p[l],p[l]*b[l])
            rows[l].append((k,s,s*t,mul(f,inv(m))))
    return rows,avg


def path_coefficients(rows,p,b):
    # Composing a jump edge or the negative diagonal gives the Taylor series
    # of the transition semigroup with a signed label on each jump. At total
    # degree four, a balanced word with four real jumps vanishes after reversal.
    # Sum paths in reverse pairs by carrying signed count and first offset.
    totals = [poly() for _ in range(5)]
    counts = [0]*5
    edges = []
    for row in rows:
        diagonal = [-sum(f[k] for _,_,_,f in row) for k in range(4)]
        edges.append([(j,s,t,f) for j,s,t,f in row]+[(len(edges),0,F(0),diagonal)])
    for i,z in enumerate(p):
        def walk(a,r,h,t,prob):
            if r:
                sgn = int(h>0)-int(h<0) if h else int(t>0)-int(t<0)
                counts[r] += 1
                if sgn:
                    for l,c in enumerate(prob):
                        totals[r][l+r] += sgn*c/factorial(r)
            if r==4:
                return
            for j,s,k,f in edges[a]:
                P = [sum(prob[t]*f[l-t] for t in range(l+1)) for l in range(4-r)]
                walk(j,r+1,h+s,t+k,P)
        walk(i,0,0,0,poly(z,z*b[i]))
    return totals,counts


def test(n,u,v,sgn,clock,source):
    es,w,y = source
    y = [sgn*z for z in y]
    p,a,D,m,c,V,U,H = features(es,w,y)
    d = u+v*(1-u*u)
    lam = d*(1-u*u)/(2*u)
    C = (1-u*u)*d/48
    mean = sum(r*t for r,t in zip(p,D))
    # Use the exact value even if the rational approximation to the root
    # makes the individual balance residuals of the stationarity equations tiny.
    assert mean==2*m
    if clock=="equal":
        b = [-lam*x for x in a]
    elif clock=="tuned":
        b = [-lam*(x+t-mean)/2 for x,t in zip(a,D)]
    else:
        assert clock=="other"
        b = [F(j-2,11) for j in range(n)]
        mu = sum(r*t for r,t in zip(p,b))
        b = [x-mu for x in b]
    assert sum(x*r for x,r in zip(p,b))==0
    rows,avg = scatter(es,w,y,p,b,u,v)
    tol,counts = path_coefficients(rows,p,b)
    ref = [[(0,1,0,poly((1+u)/2)),(0,-1,0,poly((1-u)/2))]]
    hom = path_coefficients(ref,[F(1)],[F(0)])[0]
    parts = [[(a-z)/C for a,z in zip(r,s)] for r,s in zip(tol,hom)]
    total = [sum(t) for t in zip(*parts)]
    loss = sum(r*(z+lam*(x+t-mean)/2)**2 for r,x,t,z in zip(p,a,D,b))
    Q = -18*m-(8*u*d+12*lam)*c+3*lam*V-12*loss/lam
    assert total==[0,0,0,12*m,Q]
    assert [r[4] for r in parts[1:]]==[
        -(8*u*d+12*lam)*c,6*m+3*lam*V-12*loss/lam,-24*m,0]
    return dict(N=n,u=u,v=v,sign=sgn,clock=clock,path_counts=counts,
                order_four_by_factor=[shown(x[4],x[4],16) for x in parts[1:]],
                ratio=shown(Q,Q,18))

def check_movie():
    # All path enclosures, both clocks and both reflections.
    tests = json.loads((ROOT/"fourth_movie.json").read_bytes())["trials"]
    data = json.loads((ROOT/"fourth.json").read_bytes())["even"]
    assert len(tests)==12
    counts = {}
    for r in data:
        n = r["N"]
        selected = r["selected_sign"]
        trials = [t for t in tests if t["N"]==n]
        assert [F(z["x"]) for z in trials]==[F(1,2**i) for i in [9,15,21,27]]
        for trial in trials:
            h = F(trial["x"])
            c = trial["choices"]
            for key,v in c.items():
                assert F(v["tuned"]["error"][1])<F(v["equal"]["error"][0])
                for k in ("equal","tuned"):
                    assert r["v_one"][key][k]==v[k]["target"]
                    assert max(abs(F(x)) for x in v[k]["deviation"])<h
                bounds = v["gain"]
                dest = r["v_one"][key]["gain"]
                assert min(map(F,bounds))>0
                if h==F(1,2**27):
                    assert max(abs(F(a)-F(b)) for a in bounds for b in dest)<F(2,10**11)
            assert F(c[str(selected)]["tuned"]["error"][1])<F(c[str(-selected)]["tuned"]["error"][0])
        counts[n]=4*len(trials)
    return counts


def run():
    samples = []
    for n in [4,6,8]:
        es,w,y,_,_ = anchor(n)
        # The representative at six and eight is rounded on the free edges.
        # Use the saved weights and recompute the rank offsets to avoid
        # relying on any numerical gradient or Newton output.
        d = [F(0) for e in es]
        for side,i in product([0,1],range(n)):
            o = sorted((j for j,e in enumerate(es) if e[side]==i),key=y.__getitem__)
            t = sum(w[j] for j in o)
            for k,j in enumerate(o):
                d[j] += (sum(w[e] for e in o[:k])-sum(w[e] for e in o[k+1:]))/(4*t)
        assert y==d
        for j,(s,k) in enumerate(product([1,-1],["equal","tuned","other"])):
            # Formal pairs (u,v) test rational identities, not physical points.
            u,v = [(F(3,4),F(1)),(F(2,5),F(3,7)),(F(9,10),F(3,2))][j%3]
            z = test(n,u,v,s,k,(es,w,d))
            print(n,s,k,z["ratio"],flush=True)
            samples.append(z)
    return dict(formal=samples,physical_checks=check_movie())


if __name__=="__main__":
    emit("fourth_audit.json",run())
