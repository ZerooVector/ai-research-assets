"""Global orientation and order screen. All pruning bounds are rational lower bounds."""
from hashlib import sha256
from itertools import combinations
from math import isqrt, prod
from functools import lru_cache
import json
from arith import ROOT, emit, shown, ceil
from eight_graph import F, V, I, J, Flow, graphs, cubic, TARGET, WIN
from six import inverse, mul, tr, pos, dot, mids

U = 10**13
M = 10**12
P = 10**6


@lru_cache(maxsize=None)
def count_graphs(seq):
    """Independently count every labelled graph with this outdegree vector."""
    n = len(seq)
    if n==0:
        return 1
    if seq[0]<0 or seq[-1]>=n:
        return 0
    # Choose in-neighbors of first, deleting its incident arcs.
    return sum(count_graphs(tuple(sorted(d-(j in incoming)
                              for j,d in enumerate(seq[1:]))))
               for incoming in combinations(range(n-1),n-1-seq[0]))


def degree():
    # Contributions from one vertex, using p for one-sided mass.
    base = (F(1,9)+F(1,16))/2
    bad = (F(1,4)+F(1,25))/2
    p = F(3,50)
    assert base+(bad-base)*p>TARGET
    # Jensen after removing the vertex. (1-2p)^3/(9(1-p)^2)
    # is convex, so lower bound by the tangent at p=0, add bad*p.
    assert bad<F(4,9)
    assert F(1,9)+(bad-F(4,9))*p>TARGET
    return [base,bad,p]


def integer_inverse(H):
    # Positive Bareiss pivots certify positive definiteness. Augmented Gauss-Jordan.
    n = len(H)
    assert all(len(t)==n for t in H) and H==tr(H)
    A = [r+[int(j==i) for j in range(n)] for i,r in enumerate(H)]
    old = 1
    for k in range(n):
        z = A[k]
        c = z[k]
        assert c>0
        for i in range(n):
            if i==k:
                continue
            a = A[i]
            v = a[k]
            for j in range(k+1,2*n):
                w,rem = divmod(c*a[j]-v*z[j],old)
                assert rem==0
                a[j] = w
        old = c
    B = [r[n:] for r in A]
    assert B==tr(B)
    assert all(x==old*(i==j) for i,row in enumerate(mul(B,H)) for j,x in enumerate(row))
    return B,old


def projection(info,w):
    # Integer directions: K maps 20 free coordinates to the 28 edges.
    K = [[int(x) for x in a] for a in info.K]
    assert K==info.K
    mat = mul(info.L,K)
    q = info.normalized(w)
    jac = []
    for i,a in enumerate(info.rows):
        for e in a:
            r = q[i][e]
            z = [int(x*r.denominator-r.numerator*y) for x,y in zip(K[e],mat[i])]
            jac.append((i,e,r,z))
    return K,jac


def metric(info,K,jac,high,lowedge):
    # Sum weighted squares with all 210 coefficients rounded down.
    # Subtract n grid units from the diagonal before inversion.
    n = 20
    A = [[0]*n for _ in range(n)]
    for i,e,q,z in jac:
        coefficient = (q+lowedge[e]/(2*high[i]))/high[i]
        c,d = coefficient.numerator*M,coefficient.denominator*q.denominator**2
        for k,t in enumerate(z):
            if not t:
                continue
            row = A[k]
            u = t*c
            for j in range(k+1):
                if z[j]:
                    row[j] += (u*z[j])//d
    # Each entry error is <56/M, operator norm <20*56/M.
    for i in range(n):
        A[i][i] -= 56*n
        for j in range(i):
            A[j][i] = A[i][j]
    inv,den = integer_inverse(A)
    G = mul(mul(K,inv),tr(K))
    return G,F(M,den)


def radius(g,alpha):
    return F(1+isqrt((g*P*P*alpha.numerator)//alpha.denominator),P)


def ellipsoid(info,w,delta,rounds=6):
    K,jac = projection(info,w)
    p = info.p(w)
    low,high,le = [F(0)]*16,[F(1,3)]*16,[F(0)]*28
    history = []
    for _ in range(rounds):
        G,c = metric(info,K,jac,high,le)
        t = c*delta
        for i,a in enumerate(info.rows):
            r = radius(sum(G[k][j] for k in a for j in a),t)
            low[i] = max(low[i],F(((p[i]-r)*P)//1,P))
            high[i] = min(high[i],F(ceil((p[i]+r)*P),P))
        le = [max(le[j],F(((w[j]-radius(G[j][j],t))*P)//1,P)) for j in J]
        history.append([min(low),max(high),min(le)])
    assert min(low)>0 and min(le)>0
    G,c = metric(info,K,jac,high,le)
    return low,high,le,G,c,history


def bank(info,w,low,high,le):
    # For q-q0 with zero sum, cumulative coordinates z:
    # q-q0 = C z, midpoint differences = E z.
    # B = E [C' diag(low*(q0+le/(2*high))) C]^-1 E'.
    q = info.normalized(w)
    tables = []
    for i,orders in enumerate(info.orders):
        spec = []
        for o in orders:
            n = len(o)
            C = [[int(j==k)-int(j==k+1) for k in range(n-1)] for j in range(n)]
            E = [[F(abs(x),2) for x in r] for r in C]
            H = mul(tr(C),[[x*low[i]*(q[i][e]+le[e]/(2*high[i])) for x in r]
                            for e,r in zip(o,C)])
            assert pos(H)
            B = mul(mul(E,inverse(H)),tr(E))
            assert B==tr(B)
            # Round to a dominating matrix. Scalar row sums give an even simpler bound.
            R = [[(u*U)//1 for u in row] for row in B]
            for k in range(n):
                R[k][k] += n
            diag = {e:sum(map(abs,R[k])) for k,e in enumerate(o)}
            mid = {e:(v*U)//1 for e,v in mids(o,q[i]).items()}
            spec.append((mid,R,diag))
        tables.append(spec)
    return tables,[ceil(U/(3*x)) for x in le]


def edge_costs(info,tables,base):
    adj = [{} for i in I]
    for e,(i,j) in enumerate(info.ed):
        j += 8
        cost = []
        for a,H,x in tables[i]:
            row = []
            for b,T,y in tables[j]:
                # |middle difference| >= (abs(a-b)-1)_+ / U.
                t = max(0,abs(a[e]-b[e])-1)
                row.append(t*t//(base[e]+x[e]+y[e]))
            cost.append(row)
        adj[i][j],adj[j][i] = cost,tr(cost)
    return adj

def branch(info,adj,limit):
    # cost = fixed/fixed edges plus the independently minimized costs on
    # edges running from each unassigned vertex to assigned vertices.
    scores = [[0]*len(o) for o in info.orders]
    mins = [0]*16
    key = [0]*16
    count = [0]*17
    orders = []
    def visit(left,acc):
        count[len(left)] += 1
        if not left:
            orders.append(bytes(key))
            return
        rem = limit-acc
        def rank(v):
            top = mins[v]+rem
            return (sum(x<top for x in scores[v]),-mins[v],-len(adj[v]),v)
        u = min(left,key=rank)
        other = left-{u}
        pre = [(v,B,scores[v],mins[v]) for v,B in adj[u].items() if v in other]
        ceiling = rem+mins[u]
        for k,d in enumerate(scores[u]):
            if d>=ceiling:
                continue
            val = d
            for v,B,sv,old in pre:
                t = [y+x for y,x in zip(sv,B[k])]
                best = min(t)
                val += best-old
                if val>=ceiling:
                    break
                scores[v],mins[v] = t,best
            else:
                key[u] = k
                visit(other,acc+val-mins[u])
        for v,B,sv,old in pre:
            scores[v],mins[v] = sv,old
    visit(set(I),0)
    assert len(set(orders))==len(orders)
    return count,sorted(orders)


def matrix_filter(info,tables,base,keys,cutoff):
    # Precompute diagonal upper bounds and integer quadratic forms.
    # Test a few directions x using 2 tau.x - x' H x.
    # The trial directions and the pruning tests
    # use only integers, with explicit errors for the rounded midpoints.
    results = []
    counts = [0]*5
    scale = 10**10
    for order in keys:
        blocks = []
        tau = [0]*28
        diag = base.copy()
        for i,j in enumerate(order):
            mid,A,d = tables[i][j]
            o = info.orders[i][j]
            blocks.append((o,A))
            for e in o:
                tau[e] += mid[e] if i<8 else -mid[e]
                diag[e] += d[e]

        def mult(v):
            h = [q*r for q,r in zip(base,v)]
            for o,A in blocks:
                if len(o)==3:
                    a,b,c = o
                    x,y,z = v[a],v[b],v[c]
                    for e,(m,n,p) in zip(o,A):
                        h[e] += x*m+y*n+z*p
                else:
                    a,b,c,d = o
                    x,y,z,w = v[a],v[b],v[c],v[d]
                    for e,(m,n,p,q) in zip(o,A):
                        h[e] += x*m+y*n+z*p+w*q
            return h

        # Deterministic Jacobi-preconditioned CG. Integer quantization of search
        # directions and step lengths avoids platform-dependent branches.
        g = tau
        x = [0]*28
        v = [round_int(f*scale,d) for f,d in zip(g,diag)]
        for k in range(4):
            Av = mult(v)
            den = sum(a*b for a,b in zip(v,Av))
            if den<=0:
                break
            step = sum(a*b for a,b in zip(g,v))*scale
            x = [s+round_int(step*t,den) for s,t in zip(x,v)]
            Ax = mult(x)
            value = sum(t*(2*scale*m-h)-2*scale*abs(t) for t,m,h in zip(x,tau,Ax))
            if value>=cutoff*scale**2:
                counts[k] += 1
                break
            nxt = [round_int((s*scale-h),d) for s,h,d in zip(tau,Ax,diag)]
            g = [s-round_int(h,scale) for s,h in zip(tau,Ax)]
            beta = sum(t*m for t,m in zip(Av,nxt))
            v = [s-round_int(beta*t,den) for s,t in zip(nxt,v)]
        else:
            counts[4] += 1
            results.append(order)
            continue
        if den<=0:
            counts[4] += 1
            results.append(order)
    assert sum(counts)==len(keys) and len(results)==counts[4]
    return counts,[k.hex() for k in results]


def round_int(a,b):
    return (a+b//2)//b


def process(i,graph,size,raw):
    info = Flow(graph)
    w = info.center(raw)
    g = cubic(info,w)
    c,phi = info.support(g)
    assert c>0
    z = {"orientation":i, "labelled":size, "cubic_support":shown(c,c,16)}
    if c>=TARGET:
        return z
    delta = TARGET-c
    lo,hi,le,G,alpha,hist = ellipsoid(info,w,delta)
    tables,base = bank(info,w,lo,hi,le)
    adj = edge_costs(info,tables,base)
    cut = ceil(U*delta)
    counts,keys = branch(info,adj,cut)
    stats,passed = matrix_filter(info,tables,base,keys,cut)
    z.update(rounds=hist, lower_mass=lo[:8], upper_mass=hi[:8], lower_weight=le,
             initial_orders=prod(len(o) for o in info.orders),
             branch_counts=counts, matrix_counts=stats,
             order_sha256=sha256(b"".join(keys)).hexdigest(), keys=passed)
    return z


def run():
    degree()
    groups = graphs()
    total = count_graphs((3,3,3,3,4,4,4,4))
    assert total==sum(v for g,v in groups)==46144
    source = json.loads((ROOT/"eight_centers.json").read_bytes())
    assert len(groups)==len(source)==50
    ans = []
    for i,(graph,size) in enumerate(groups):
        d = process(i,graph,size,source[i]["raw"])
        ans.append(d)
        if "keys" in d:
            print(i,d["branch_counts"][0],d["matrix_counts"],flush=True)
    assert bytes(WIN).hex() in ans[0]["keys"]
    return {"threshold":TARGET, "labelled":total,"classes":ans}


if __name__=="__main__":
    emit("eight_screen.json",run())
