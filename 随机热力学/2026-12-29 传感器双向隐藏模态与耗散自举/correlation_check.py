"""Exact operator algebra including noncommuting blocks and singular metrics."""
from verify import F, mm, mv, prod, trans, col, diag, inv, emit
from itertools import product


def add(x,y,sign=1):
    if isinstance(x[0],list):
        return [add(a,b,sign) for a,b in zip(x,y,strict=True)]
    return [a+sign*b for a,b in zip(x,y,strict=True)]


def sub(x,y):
    return add(x,y,-1)


def mul(x,a):
    if isinstance(x[0],list):
        return [mul(row,a) for row in x]
    return [a*v for v in x]


def block(A,B,C,D):
    return [x+y for x,y in zip(A+C,B+D,strict=True)]


def proj(N):
    return mm(mm(N,inv(mm(trans(N),N))),trans(N))


def gram(A):
    return mm(trans(A),A)


def exactsolve(A,b):
    """Free coordinates zero. Inconsistent RHS returns None."""
    n = len(b)
    w = [row+[v] for row,v in zip(A,b,strict=True)]
    pivots = []
    for i in range(n):
        t = len(pivots)
        j = next((j for j in range(t,n) if w[j][i]),None)
        if j is None:
            continue
        pivots.append(i)
        w[t],w[j] = w[j],w[t]
        w[t] = mul(w[t],1/w[t][i])
        for j in range(n):
            if j!=t:
                w[j] = sub(w[j],mul(w[t],w[j][i]))
    if any(v[-1] for v in w[len(pivots):]):
        return None
    x = col(n,0)
    for i,p in enumerate(pivots):
        x[p] = w[i][-1]
    assert mv(A,x)==b
    return prod(b,x)


def examples(d,g):
    I = diag(col(2))
    O = mul(I,0)
    # Graph of M is invariant for K-CU. The off-diagonal block of C
    # solves M C12 M v - C12^T u = M K1 - K2 M.
    U,V = g+d,g-d
    for i in range(3):
        M = [[F(1+i,3),F(-1,4)],[F(1,5),F(2+i,7)]]
        K1 = add(mul(I,3),mul(gram([[F(1),F(1,2)],[F(0),F(1)]]),F(1,50)))
        K2 = add(mul(I,3),mul(gram([[F(1),F(-1)],[F(0),F(1,3)]]),F(1,60)))
        def mat(v):
            return [v[:2],v[2:]]
        def map12(v):
            Y = mat(v)
            return sum(sub(mul(mm(mm(M,Y),M),V),mul(trans(Y),U)),[])
        W = trans([map12(v) for v in diag(col(4))])
        rhs = sum(sub(mm(M,K1),mm(K2,M)),[])
        B = mat(mv(inv(W),rhs))
        assert sum(q*q for q in sum(B,[]))<F(1,10)
        C = block(O,B,trans(B),O)
        K = block(K1,O,O,K2)
        yield "mixed"+str(i),K,C,proj(I+M)
    # Fully correlated channels and a singular intra-phase generator.
    for label,r,k in [("deterministic",1,3),("both_singular",1,0),
                      ("missing_internal",F(1,2),0),("independent",0,2)]:
        C = block(O,mul(I,r),mul(I,r),O)
        K = mul(diag(col(4)),k)
        x = (g+d)/(g-d)
        # An invariant graph with M^2 = (g+d)/(g-d) I.
        M = [[F(0),F(1)],[x,F(0)]]
        yield label,K,C,proj(I+M)


def case(d,g,data):
    name,K,C,P = data
    I = diag(col(4))
    D = diag([-d,-d,d,d])
    U,V = sub(mul(I,g),D),add(mul(I,g),D)
    W = g*g-d*d
    Q = sub(I,P)
    H = add(mm(U,P),mm(V,Q))
    B = sub(K,mm(C,H))
    assert P==trans(P)==mm(P,P) and mm(K,D)==mm(D,K)
    assert mm(C,D)==mul(mm(D,C),-1)
    assert mm(B,P)==mm(P,B)
    assert mm(H,B)==sub(mm(K,H),mul(C,W))
    S = sub(mm(H,H),mul(I,W))
    assert mm(S,inv(S))==I
    if name.startswith("mixed"):
        assert B!=trans(B) and mm(K,C)!=mm(C,K) and mm(K,P)!=mm(P,K)
    diag12 = diag(col(12))
    probes = diag12+[add(x,y) for i,x in enumerate(diag12) for y in diag12[:i]]
    feasible = 0
    checked = 0
    def calc(v):
        nonlocal feasible,checked
        a,b,t = v[:4],v[4:8],v[8:]
        Z = add(a,b)
        w = sub(a,mv(P,Z))
        f,j = mv(U,a),mv(V,b)
        N,L = mv(U,mv(P,t)),mv(V,mv(Q,t))
        xi = mul(mv(D,sub(mv(sub(mm(U,add(I,C)),K),f),N)),1/(2*d*d))
        ze = mul(mv(D,sub(L,mv(sub(mm(V,add(I,C)),K),j))),1/(2*d*d))
        alpha = sub(mul(mv(V,xi),1/W),mul(mv(U,ze),1/W))
        beta = add(sub(f,j),sub(xi,ze))
        y = add(t,mv(B,Z))
        rx,ry = sub(mv(H,Z),y),sub(mul(Z,W),mv(H,y))
        assert sub(rx,mul(mv(add(I,C),mv(D,w)),2))==mul(mv(D,alpha),2)
        assert add(ry,mul(mv(K,mv(D,w)),2))==mul(mv(D,beta),2)
        va = exactsolve(sub(I,C),alpha)
        vb = exactsolve(K,beta)
        vx = exactsolve(add(I,C),rx)
        vy = exactsolve(K,ry)
        assert (va is None)==(vx is None)
        assert (vb is None)==(vy is None)
        # Check the scalar cross terms even outside the permitted ranges.
        R = sub(P,Q)
        assert (prod(w,mv(sub(K,mul(C,g)),w))+prod(b,mv(sub(K,mm(C,U)),a))
                +prod(mv(R,w),mv(B,Z)))==0
        assert g*prod(w,w)+prod(mv(R,w),mv(trans(H),Z))==-g*prod(a,b)-prod(w,mv(D,Z))
        checked += 1
        if va is None or vb is None:
            return
        left = g*va+vb+(prod(j,mv(sub(K,mm(U,C)),f))+prod(f,L)+prod(j,N))/W
        right = -g*prod(a,b)-prod(w,mv(D,Z))+(g*vx+vy)/(4*d*d)
        assert left==right and vx>=0 and vy>=0
        if Z!=col(4,0):
            assert vx+vy>0
        feasible += 1
    for v in probes:
        calc(v)
    # Include compatible directions when K and/or I+C have kernels.
    for a,b in product(I,I):
        Z = add(a,b)
        t1 = sub(mv(H,Z),mv(B,Z))
        t2 = sub(mv(inv(H),mul(Z,W)),mv(B,Z))
        calc(a+b+t1)
        calc(a+b+t2)
        calc(a+mul(a,-1)+col(4,0))
    if name=="both_singular":
        # Select an admissible direction also having Z!=0.
        S = sub(mm(H,H),mul(I,W))
        Z = mv(inv(S),mv(H,mv(add(I,C),I[0])))
        t = sub(mv(inv(H),mul(Z,W)),mv(B,Z))
        prev = feasible
        calc(Z+col(4,0)+t)
        assert prev+1==feasible
    return dict(name=name,d=d,g=g,K=K,C=C,P=P,checked=checked,compatible=feasible)


if __name__=="__main__":
    rows = [case(d,g,c) for d,g in [(F(3,5),F(12,5)),(F(1,3),F(11,5))]
            for c in examples(d,g)]
    print("tested",sum(r["checked"] for r in rows),"compatible",sum(r["compatible"] for r in rows))
    emit("correlation_check.json",rows)
