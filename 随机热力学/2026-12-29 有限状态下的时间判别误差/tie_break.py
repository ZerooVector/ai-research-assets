"""Tie splitting at positive times. Exact counting and a direct fixed-budget experiment."""
from itertools import product
from arith import F,emit,shown
from fourth import anchor, Iv
from fourth_movie import G,tanh_n,simulate


def graph(n):
    if n%2==0:
        es,w,y = anchor(n)[:3]
    else:
        k = (n-1)//2
        es = [(i,(i+j)%n) for i in range(n) for j in range(1,k+1)]
        w = [F(1,len(es))]*len(es)
        y = [F(2*j-1-k,2*k) for i in range(n) for j in range(1,k+1)]
    return list(map(tuple,es)),w,y


def ties(n):
    es,w,y = graph(n)
    rank = {z:j for j,z in enumerate(sorted(set(y)))}
    L = {}
    for k,(u,v) in enumerate(es):
        L[u,v],L[v,u] = (k,1,rank[y[k]]),(k,-1,rank[y[k]])
    groups = {}
    verified = []
    for size in range(1,5):
        words = count = 0
        for a in product(range(n),repeat=size+1):
            if any(i==j for i,j in zip(a,a[1:])):
                continue
            words += 1
            b,h = [0]*len(rank),[0]*len(es)
            for i,j in zip(a,a[1:]):
                k,s,q = L[i,j]
                b[q] += s
                h[k] += s
            if any(b) or not any(h):
                continue
            assert size==4 and a[0]==a[-1]
            rec = groups.setdefault(tuple(h),[a,0])
            rec[1] += 1
            count += 1
        assert words==n*(n-1)**size
        verified.append([words,count])
    assert all(k==4 for a,k in groups.values())
    assert len(groups)=={3:0,4:2,5:10,6:6,7:42,8:12,9:108}[n]
    return dict(n=n,edges=es,classes=[rank[z] for z in y],counts=verified,
                tied=[dict(net=k,word=a,multiplicity=t) for k,(a,t) in sorted(groups.items())])


def perturb(n,x,cut,factor):
    # Split a reflected pair on four sites, or a translation pair on five.
    # At zero perturbation the two roles are exactly symmetric.
    es,w,y = graph(n)
    pos = [es.index(t) for t in [(0,1),(2,3)]]
    assert y[pos[0]]==y[pos[1]] and w[pos[0]]==w[pos[1]]
    u = tanh_n(F(1))
    d = u+1-u**2
    ticks = [round(d.mid()*v*G/2) for v in y]
    k = round(factor*x*x*G)
    ticks[pos[0]] += k
    ticks[pos[1]] -= k
    def f(z):
        a = Iv(0)
        for q,v in zip(ticks,w):
            t = 1+z+x*q/G
            a += v*(t-u/tanh_n(t))
        return a
    l,r = -x,x
    for _ in range(150):
        h = (l+r)/2
        val = f(h)
        if val.r<0:
            l = h
        elif val.l>0:
            r = h
        else:
            break
    assert f(l).r<0<f(r).l and r-l<F(1,10**44)
    # Each machine uses an exactly constant escape rate.
    den = Iv(0)
    rows = [[] for _ in range(n)]
    for (a,b),q,v in zip(es,ticks,w):
        t = Iv(tanh_n(1+l+x*q/G).l,tanh_n(1+r+x*q/G).r)
        z = v/t
        den += z
        rows[a].append((b,1,q,(z+v)/2))
        rows[b].append((a,-1,-q,(z-v)/2))
    rows = [[(b,s,q,v/den) for b,s,q,v in L] for L in rows]
    p = [sum(v for b,s,q,v in L) for L in rows]
    V,obs = simulate(x,cut,rows,p,[l,r])
    return V,dict(factor=factor,ticks=ticks,raw_shift=[l,r],**obs)

def predicted(n,record):
    # Leading signed gain on splitting two marked edges by a*x^3.
    es,w,y = graph(n)
    a,b = [es.index(t) for t in [(0,1),(2,3)]]
    p = [sum(r for r,(i,j) in zip(w,es) if i==k) for k in range(n)]
    u = tanh_n(F(1))
    d = u+1-u*u
    L = Iv(0)
    for rec in record["tied"]:
        code,word = rec["net"],rec["word"]
        def mass(path):
            r = Iv(p[path[0]])
            for i,j in zip(path,path[1:]):
                s = 1 if (i,j) in es else -1
                k = es.index((i,j) if s==1 else (j,i))
                r = r*w[k]*(1+s*u)/(2*p[i])
            return r
        # Rotations have the same transition product, but their initial masses differ.
        path = word[:-1]
        weights = [mass(path[j:]+path[:j]+path[j:j+1]) for j in range(4)]
        products = [v/p[i] for i,v in zip(path,weights)]
        assert max(z.l for z in products)<=min(z.r for z in products)
        L += abs(code[a]-code[b])*sum(weights)/24
    H = (1-u*u)*(w[a]+w[b])/d
    z = L/(2*H)
    return dict(linear=L.show(24),quadratic=H.show(24),best_amplitude=z.show(24),
                gain=(L*z-H*z*z).show(24)),L,H


def run():
    records = [ties(n) for n in range(3,10)]
    trials = []
    for n in [4,5]:
        data,L,H = predicted(n,records[n-3])
        print(n,data,flush=True)
        for j,cut in [(5,12),(9,10),(14,10)]:
            x = F(1,2**j)
            base,obs = perturb(n,x,cut,F(0))
            row = dict(n=n,x=x,cut=cut,forecast=data,base=obs,cases=[])
            for a in [F(1,1000),F(-1,1000),F(1,100),F(1,10)]:
                cur,rec = perturb(n,x,cut,a)
                diff = (cur-base)/x**7
                target = abs(a)*L-a*a*H
                assert diff.l>0 if abs(a)==F(1,1000) else diff.r<0
                delta = diff-target
                print(n,x,a,diff.show(16),delta.show(15),flush=True)
                rec.update(normalized=diff.show(16),forecast=target.show(16),
                           difference=delta.show(16))
                row["cases"].append(rec)
            trials.append(row)
    return dict(grid=G,counts=records,tests=trials)


if __name__=="__main__":
    emit("tie_break.json",run())
