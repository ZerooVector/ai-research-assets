"""Separate checks of tournament coverage, order enumeration and final duality.
Uses the same mathematical screen, with separate graph expansion, list cost
tables, recursion, matrix arithmetic, pair derivative and positivity checks.
"""
from arith import F, emit, shown, ROOT
from itertools import combinations, permutations, product
from hashlib import sha256
from math import prod
import json
from eight_graph import graphs, Flow


def all_graphs(data):
    # Generate the degree-sorted tournaments without any internal/external split.
    # Code by the bits selecting the lower-triangular orientations.
    def pack(es):
        return sum(1<<(x*(x-1)//2+y) for x,y in es if x>y)
    def generate(d,code):
        j = 8-len(d)
        if j==8:
            yield code
            return
        if min(d)<0 or max(d)>=len(d):
            return
        for U in combinations(range(1,len(d)),d[0]):
            other = tuple(d[k]-(k not in U) for k in range(1,len(d)))
            bits = pack((j+k,j) for k in range(1,len(d)) if k not in U)
            yield from generate(other,code|bits)
    left = set(generate((4,)*4+(3,)*4,0))
    assert len(left)==46144
    perms = [a+b for a,b in product(permutations(range(4)),permutations(range(4,8)))]
    sizes = []
    for es,count in data:
        codes = set()
        for p in perms:
            codes.add(pack((p[a],p[b]) for a,b in es))
            r = p[4:]+p[:4]
            codes.add(pack((r[b],r[a]) for a,b in es))
        assert len(codes)==count and codes<=left
        sizes.append(count)
        left -= codes
    assert not left
    return sizes


def tables(info,w,rec):
    # The inverse in cumulative coordinates is a weighted Brownian bridge
    # covariance. Check rounded costs without matrix inversion.
    scale = 10**13
    a,b,l = (list(map(F,rec[k])) for k in ("lower_mass","upper_mass","lower_weight"))
    spec = []
    for i,orders in enumerate(info.orders):
        assert set(orders)|{t[::-1] for t in orders}==set(permutations(info.rows[i]))
        if i==4:
            assert not set(orders)&{t[::-1] for t in orders}
        line = []
        for o in orders:
            p = sum(w[j] for j in o)
            z = [F(0)]
            mid = {}
            for j in o:
                q = w[j]/p
                mid[j] = (scale*(sum(w[k] for k in o[:o.index(j)])+w[j]/2)/p)//1
                z.append(z[-1]+1/(a[i%8]*(q+l[j]/(2*b[i%8]))))
            def kernel(x,y):
                return min(z[x],z[y])-z[x]*z[y]/z[-1]
            R = {}
            for s,j in enumerate(o):
                R[j] = {}
                for t,k in enumerate(o):
                    v = sum(kernel(s+x,t+y) for x,y in product([0,1],repeat=2))/4
                    R[j][k] = (v*scale)//1+len(o)*(j==k)
            diag = {j:sum(abs(x) for x in row.values()) for j,row in R.items()}
            line.append((mid,R,diag))
        spec.append(line)
    base = [-((-scale/(3*u))//1) for u in l]
    C = [{} for _ in range(16)]
    for j,(u,v) in enumerate(info.ed):
        v += 8
        A = tuple(tuple(max(0,abs(r[j]-s[j])-1)**2//(base[j]+d[j]+e[j])
                        for s,Y,e in spec[v]) for r,X,d in spec[u])
        C[u][v],C[v][u] = A,tuple(zip(*A))
    return spec,base,C


def cover(info,C,limit):
    # Each active node has its own list of cost vectors. No shared mutable state.
    # Branch first on lists with many assigned neighbors at equal domain size.
    ans = []
    count = [0]*17
    def recurse(prefix,rows,budget):
        n = len(rows)
        count[n] += 1
        if not n:
            key = bytes(dict(prefix)[k] for k in range(16))
            assert sum(C[u][v+8][key[u]][key[v+8]] for u,v in info.ed)==limit-budget
            ans.append(key)
            return
        mins = {k:min(r) for k,r in rows.items()}
        slack = budget-sum(mins.values())
        if slack<=0:
            return
        rank = lambda k:(sum(y<slack+mins[k] for y in rows[k]),
                         sum(i in rows for i in C[k]),-k)
        u = min(rows,key=rank)
        rem = rows.copy()
        row = rem.pop(u)
        neighbors = [(k,v,rem[k]) for k,v in C[u].items() if k in rem]
        for j,v in enumerate(row):
            left = slack+mins[u]-v
            if left<=0:
                continue
            new = rem.copy()
            for k,B,other in neighbors:
                new[k] = tuple(map(int.__add__,other,B[j]))
                left -= min(new[k])-mins[k]
                if left<=0:
                    break
            else:
                recurse(prefix+((u,j),),new,budget-v)
    recurse((),{k:(0,)*len(o) for k,o in enumerate(info.orders)},limit)
    return count,sorted(ans)


def screen(i,graph,raw,rec):
    info = Flow(graph)
    w = info.center(raw)
    grad = [F(0)]*28
    for a in info.rows:
        p = sum(w[j] for j in a)
        for j in a:
            grad[j] += sum((F(3,2)*(k==j)/p**2-w[k]/p**3)*w[k]**2 for k in a)
    c,phi = info.support(grad)
    assert shown(c,c,16)==rec["cubic_support"]
    gap = F(90066,10**6)-c
    if gap<=0:
        assert "keys" not in rec
        return {"class":i,"cubic":True}
    spec,base,C = tables(info,w,rec)
    cut = -((-gap*10**13)//1)
    count,keep = cover(info,C,cut)
    assert prod(map(len,info.orders))==rec["initial_orders"]
    assert len(keep)==rec["branch_counts"][0] and len(keep)==len(set(keep))
    digest = sha256(b"".join(keep)).hexdigest()
    assert digest==rec["order_sha256"]
    return {"class":i,"nodes":sum(count),"orders":len(keep),"digest":digest}

def optimum(sol):
    # Calculate both the score and its derivative from the signed pair sum.
    w,y = (list(map(F,sol[k])) for k in ("weights","centered_quantiles"))
    es = sol["ordered_pairs"]
    assert len(set(tuple(sorted(t)) for t in es))==28
    assert sum(w)==1 and min(w)>0
    d = [F(0)]*28
    b = [F(0)]*28
    mass = []
    mid = {}
    pairs = 0
    for i,t in enumerate(sol["orders"]):
        indices = [e for e,z in enumerate(es) if z[i//8]==i%8]
        assert sorted(indices,key=y.__getitem__)==t
        p = sum(w[j] for j in t)
        mass.append(p)
        for j in t:
            mid[i,j] = (sum(w[k] for k in t if y[k]<y[j])+w[j]/2)/p
        for j,k in combinations(t,2):
            pairs += 1
            v = w[j]*w[k]/p
            d[j] -= v
            d[k] += v
            u = 6*(y[k]-y[j])*v
            b[j] += u/w[j]
            b[k] += u/w[k]
            for e in t:
                b[e] -= u/p
    assert mass[:8]==mass[8:]==list(map(F,sol["stationary_mass"]))
    assert d==[4*r*s for r,s in zip(w,y)]
    score = F(3,4)*sum(t*t/u for t,u in zip(d,w))
    g = [1-x+12*v*v for x,v in zip(b,y)]
    assert g==list(map(F,sol["gradient"])) and 1-score==F(sol["feasible_loss"])
    ell = F(sol["lower_support"])
    assert 0<1-score-ell<F(1,10**118)
    assert shown(score,1-ell,115)==sol["score"]
    # Two ways to check the same support. Test vertex potentials, then all cycles.
    phi = list(map(F,sol["vertex_potentials"]))
    adj = [[] for _ in range(8)]
    for (a,c),v in zip(es,g):
        assert v+phi[a]-phi[c]>=ell
        adj[a].append((c,v))
    cost = []
    def visit(start,taken,j,s):
        for k,x in adj[j]:
            if k==start:
                cost.append((s+x)/len(taken))
            elif k>start and k not in taken:
                visit(start,taken|{k},k,s+x)
    for a in range(8):
        visit(a,{a},a,F(0))
    assert ell<=min(cost)<=1-score
    # Leading minors of the tridiagonal forms. No eigensolver.
    h = [mid[u,j]-mid[v+8,j] for j,(u,v) in enumerate(es)]
    margin = F(sol["contact_spectral_margin"])
    minors = []
    for i,t in enumerate(sol["orders"]):
        old,prev = F(0),F(1)
        for a,c in zip(t,t[1:]):
            x = ((w[a]+w[c])/mass[i]+(3 if i<8 else -3)*(h[a]-h[c])-margin)
            old,prev = prev,x*prev-(w[a]/mass[i])**2*old
            minors.append(prev)
    assert len(minors)==40 and min(minors)>0
    assert margin*F(75865,10**6)*F(1,10**114)>F(1,10**118)
    return dict(score=sol["score"],cycle_count=len(cost),
                minimum_cycle_mean=shown(min(cost),min(cost),118),pairs=pairs,
                minors=len(minors),minimum_minor=shown(min(minors),min(minors),15))


def run():
    records = json.loads((ROOT/"eight_screen.json").read_bytes())["classes"]
    raw = json.loads((ROOT/"eight_centers.json").read_bytes())
    sol = json.loads((ROOT/"eight.json").read_bytes())
    data = graphs()
    sizes = all_graphs(data)
    screened = []
    for i,((graph,size),src,rec) in enumerate(zip(data,raw,records,strict=True)):
        assert i==rec["orientation"] and size==rec["labelled"]
        table = screen(i,graph,src["raw"],rec)
        screened.append(table)
        if "orders" in table:
            print(i,table["orders"],table["nodes"],flush=True)
    tested = {x["class"]:x for x in sol["alternatives"]}
    for i,rec in enumerate(records):
        codes = set(rec.get("keys",[]))
        if not codes:
            assert i not in tested
            continue
        if i==0:
            codes.remove(sol["winning_key"])
        proof = tested[i]["lower_bounds"]
        assert codes==set(proof)
        assert min(F(z[1]) for z in proof.values())>F(sol["threshold"])
    assert list(map(list,data[0][0]))==sol["optimum"]["ordered_pairs"]
    k = list(bytes.fromhex(sol["winning_key"]))
    assert [list(t) for t in Flow(data[0][0]).choose(k)]==sol["optimum"]["orders"]
    return dict(orbit_sizes=sizes,recursion=screened,independent_optimum=optimum(sol["optimum"]))


if __name__=="__main__":
    emit("eight_audit.json",run())
