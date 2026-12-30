"""Final order certificates and exact rational sandwich for the eight-state optimum."""
from arith import emit, shown, ROOT
from fractions import Fraction as F
from collections import Counter
import json
from eight_graph import V, I, J, WIN, TARGET, graphs, cubic, Flow, differences
from eight_screen import ellipsoid
from six import tr, dot, mul, pos, rref, inverse, eye, mids, fixed_form, root_upper


def gradient(info,o,w,h,r,margin=0):
    q = info.normalized(w)
    g = [F(0)]*28
    for i,(t,v) in enumerate(zip(o,q)):
        sign = 1 if i<8 else -1
        A = fixed_form(t,v,r[i],h,sign)
        for j in range(len(A)):
            A[j][j] -= margin
        if not pos(A):
            return None
        m = mids(t,v)
        k = {}
        f = back = F(0)
        for j in reversed(t):
            k[j] = (3*(v[j]**2-h[j]**2)/2
                    +6*sign*((m[j]+v[j]/2)*h[j]+back))
            back += v[j]*h[j]
            f += v[j]*(v[j]**2/2+6*sign*h[j]*m[j]-3*h[j]**2/2)
        a = f-sum(v[j]*k[j] for j in t)
        for j in t:
            g[j] += k[j]+a
    tau = differences(o,q)
    assert dot(g,w)==dot(w,cubic(info,w))+3*sum(w[j]*h[j]*(2*tau[j]-h[j]) for j in J)
    return g


def eliminate(i,info,keys,fits,center):
    w = info.center(center)
    c = info.support(cubic(info,w))[0]
    delta = TARGET-c
    lo,hi,le,G,alpha,hist = ellipsoid(info,w,delta)
    r = [[le[j]/hi[k] if j in a else F(0) for j in J] for k,a in enumerate(info.rows)]
    assert set(keys)==set(fits)
    proof = {}
    for code in keys:
        k = tuple(bytes.fromhex(code))
        if i==0 and k==WIN:
            continue
        data = fits[code]
        v = info.center(data[2])
        o = info.choose(k)
        tau = differences(o,info.normalized(v))
        for j in range(20,0,-1):
            t = F(j,20)
            x = [t*a+(1-t)*b for a,b in zip(v,w)]
            g = gradient(info,o,x,[t*a for a in tau],r,F(1,100000))
            if g is None:
                continue
            proj = [dot(row,g) for row in G]
            low = dot(g,w)-root_upper(delta*alpha*dot(g,proj),10**14)
            if low>TARGET:
                proof[code] = [j,shown(low,low,12)[0]]
                break
        assert code in proof,(i,code)
    return {"class":i,"alternatives":len(proof),"factor_counts":
            dict(sorted(Counter(v[0] for v in proof.values()).items())),
            "minimum":min((v[1] for v in proof.values()),default=None),
            "lower_bounds":proof}


def symmetry(info):
    # Variables are weights constant on the reflection orbits.
    rev = [info.ed.index(((j+4)%8,(i+4)%8)) for i,j in info.ed]
    order = info.choose(WIN)
    assert all(tuple(rev[j] for j in t)==order[(i+4)%8+(8 if i<8 else 0)]
               for i,t in enumerate(order))
    reps = [i for i in J if i<=rev[i]]
    m = len(reps)
    expand = [[int(k==j or k==rev[j]) for k in reps] for j in J]
    M = mul(info.M,expand)
    eq = [a+[int(i==0)] for i,a in enumerate(M)]
    mat,piv = rref(eq)
    free = [i for i in range(m) if i not in piv]
    assert len(piv)==5 and m==16 and len(free)==11
    gen = eye(m)
    const = [F(0)]*m
    for j,a in zip(piv,mat):
        const[j] = a[-1]
        gen[j] = [-x for x in a[:-1]]
    offset = [dot(r,const) for r in expand]
    K = mul(expand,[[p[i] for i in free] for p in gen])
    assert all(not a for row in mul(info.M,K) for a in row)
    assert [dot(row,offset) for row in info.M]==[1]+[0]*7
    assert [K[reps[j]] for j in free]==eye(11)
    return rev, [reps[j] for j in free],offset,K


def expand(offset,K,u):
    return [x+dot(r,u) for r,x in zip(K,offset)]


def hessian(info,o,w,K):
    # Along a line, R = (sum of signed weights) / p in each order list.
    # 1-L = 3/4 sum w_e (R_out + R_in)^2. Direct second derivative.
    n = len(K[0])
    h = [F(0)]*28
    dg = [[F(0)]*n for j in J]
    triples = []
    for i,a in enumerate(o):
        s = sum(w[j] for j in a)
        u = [sum(K[j][k] for j in a)/s for k in range(n)]
        m = F(0)
        d = [F(0)]*n
        for j in a:
            t = (2*m+w[j])/s-1
            dt = [(2*v+x)/s-(1+t)*b for v,x,b in zip(d,K[j],u)]
            triples.append((j,u,dt))
            h[j] += t
            dg[j] = [b+x for b,x in zip(dg[j],dt)]
            d = [b+x for b,x in zip(d,K[j])]
            m += w[j]
    grad = [-F(3,4)*sum(K[j][i]*h[j]**2+2*w[j]*h[j]*dg[j][i] for j in J) for i in range(n)]
    a0 = [[K[e][i]*h[e]+w[e]*dg[e][i]/2 for i in range(n)] for e in J]
    # Hessian = -3/2 symmetrized sum.
    a0.extend([[-w[e]*h[e]*x for x in u] for e,u,t in triples])
    a1 = dg+[t for e,u,t in triples]
    A = mul(tr(a0),a1)
    H = [[-F(3,2)*(A[i][j]+A[j][i]) for j in range(n)] for i in range(n)]
    return grad,H


def refine(info,center):
    rev,free,offset,K = symmetry(info)
    o = info.choose(WIN)
    start = info.center(center)
    u = [(start[j]+start[rev[j]])/2 for j in free]
    trace = []
    for digits in (17,30,56,110,120):
        w = expand(offset,K,u)
        g,H = hessian(info,o,w,K)
        assert pos(H)
        trace.append([digits, shown(0,max(map(abs,g)),digits)[1]])
        # A coarse rational approximation to the inverse Hessian suffices for the step.
        scale = 10**(digits+4)
        mat = [[F(round(x*scale),scale) for x in row] for row in H]
        delta = [dot(row,g) for row in inverse(mat)]
        u = [F(round((a-b)*10**digits),10**digits) for a,b in zip(u,delta)]
    return rev,free,expand(offset,K,u),trace

def solution(info,raw):
    rev,free,w,trace = refine(info,raw)
    assert sum(w)==1 and min(w)>F(1,100)
    p = info.p(w)
    assert p[:8]==p[8:] and min(p)>F(9,100)
    o = info.choose(WIN)
    q = info.normalized(w)
    h = differences(o,q)
    margin = F(1,20)
    zero = [[F(0)]*28 for _ in I]
    g = gradient(info,o,w,h,zero,margin)
    assert g is not None
    c = dot(w,g)
    ell,phi = info.support(g)
    assert c<TARGET and 0<c-ell<F(1,10**118)
    m = [F(0)]*28
    for a,v in zip(o,q):
        for j,x in mids(a,v).items():
            m[j] += (x-F(1,2))/2
    assert dot(w,m)==0 and 12*sum(u*t*t for u,t in zip(w,m))==1-c
    assert all(w[rev[j]]==w[j] and m[rev[j]]==m[j] for j in J)
    assert len(set(m))==16
    dist = min(abs(x-y) for x in set(m) for y in set(m) if x!=y)
    gap = min(m[j]-m[i] for a in o for i,j in zip(a,a[1:]))
    assert dist>F(1,100000) and gap>F(1,10)
    return dict(orders=o, score=shown(1-c,1-ell,115),
                feasible_loss=c,lower_support=ell,support_width=shown(0,c-ell,120)[1],
                contact_spectral_margin=margin,quantile_gap=shown(dist,dist,14),
                adjacent_gap=shown(gap,gap,14),stationary_mass=p[:8],weights=w,
                centered_quantiles=m,gradient=g,vertex_potentials=phi,
                ordered_pairs=info.ed,reflections=rev,free_edges=free,Newton_trace=trace)


def run():
    scr = json.loads((ROOT/"eight_screen.json").read_bytes())
    centers = json.loads((ROOT/"eight_centers.json").read_bytes())
    contacts = json.loads((ROOT/"eight_contacts.json").read_bytes())
    groups = graphs()
    assert len(scr["classes"])==len(groups)==len(centers)==50 and F(scr["threshold"])==TARGET
    checked = []
    for i,((graph,size),rec) in enumerate(zip(groups,scr["classes"])):
        assert i==rec["orientation"] and size==rec["labelled"]
        if not rec.get("keys",[]):
            assert str(i) not in contacts
            continue
        proof = eliminate(i,Flow(graph),rec["keys"],contacts[str(i)],centers[i]["raw"])
        checked.append(proof)
        print(i,proof["alternatives"],proof["minimum"],proof["factor_counts"],flush=True)
    win = bytes(WIN).hex()
    assert win in scr["classes"][0]["keys"]
    opt = solution(Flow(groups[0][0]),contacts["0"][win][2])
    return dict(threshold=TARGET,winning_key=win,alternatives=checked,optimum=opt)


if __name__=="__main__":
    emit("eight.json",run())
