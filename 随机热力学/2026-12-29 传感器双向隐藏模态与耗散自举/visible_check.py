"""Non-matched visible transitions. Exact spectral tests and physical chains."""
from verify import (F, col, trans, prod, mm, mv, inv, diag, verify, emit, cost_pairs, log_bounds, pretty)
from correlation_check import add, sub, mul, proj, exactsolve, block
from resonance import defect
from itertools import product


def build(rho,step,drive):
    d,s = F(3,5),F(4,5)
    h = 1+drive
    a,b = 1-d,1+d
    p = [F(1,2)]*2
    u = [step,2*step]
    z = [2*step,-step]
    t = h+2
    L = [[F(i//2==j) for j in (0,1)] for i in range(4)]
    S,T,M,pi = [],[],[],[]
    for x,y in [(a,b),(b,a)]:
        assert prod(z,u)==0
        W = [[l*(1-(-1)**i*c) for l,c in zip(row,u)] for i,row in enumerate(L)]
        V = [[l*(-1)**i for l in row] for i,row in enumerate(L)]
        basis = [f+g for f,g in zip(W,V)]
        S.append(basis)
        r = inv(basis)
        pi.append(mv(trans(r),p+z))
        H = [[-h,h-x],[h-y,-h]]
        G = [mul(z,t-rho*s)]*2
        J = [mul(p,c*(t-rho*s)) for c in u]
        T.append(mm(mm(basis,block(H,G,J,diag(col(2,-t)))),r))
        u = [c*s/l for c,l in zip(u,[x,y])]
        z = [c*l/s for c,l in zip(z,[x,y])]
    for i,(x,y) in enumerate([(a,b),(b,a)]):
        M.append(mm(mm(S[i],diag([x,y,rho*x,rho*y])),inv(S[1-i])))
    return (T,M,pi),L


def physical(rho,step,g):
    d = F(3,5)
    model,L = build(rho,step,g)
    T,P,weights = model
    edges = []
    dist = F(0)
    for i in range(2):
        p,q = weights[i],weights[1-i]
        for j in range(4):
            x = 1+(-1)**(i+j//2+1)*d
            y,u,v = 2-x,g+1-x,g+x-1
            ids = [k for k in range(4) if k//2!=j//2]
            t = sum(P[i][j])
            r = prod(q,trans(P[1-i])[j])/p[j]
            U = sum(T[i][j][k] for k in ids)
            V = sum(p[k]*T[i][k][j] for k in ids)/p[j]
            dist += p[j]*((t-x)**2+(r-y)**2+(U-u)**2+(V-v)**2)/2
            for k in range(j):
                edges.append((p[j]*T[i][j][k],p[k]*T[i][k][j]))
            if i==0:
                for k in range(4):
                    if k//2==j//2:
                        edges.append((p[j]*P[0][j][k],q[k]*P[1][k][j]))
                    else:
                        assert P[0][j][k]==P[1][k][j]==0
    assert min(min(e) for e in edges)>0
    result = verify(*model,d,g)
    z=1-d*d
    for B in [mm(*P),mm(*P[::-1])]:
        for i in [0,2]:
            assert B[i][i]+B[i+1][i+1]==z*(1+rho*rho)
            assert B[i][i]*B[i+1][i+1]-B[i][i+1]*B[i+1][i]==z*z*rho*rho
    l,r = cost_pairs(edges)
    a,b = [d*x for x in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    if step:
        assert dist>0 and l>b
        assert result["fwd"]==result["rev"]==[3,3]
    else:
        assert dist==0 and result["sigma"]==result["U"]
    error = defect(model,L)["difference"]
    return dict(rho=rho,step=step,distance_squared=dist,aggregation_error=error,
                normalized_cost=pretty((l-b)/dist,(r-a)/dist) if dist else None,**result)


def algebra(d,g,c,s):
    # Both signs have both phases. N is denoted by columns of n.
    I = diag(col(4))
    D = diag([-d,d,d,-d])
    X,Y = add(I,D),sub(I,D)
    U,V = sub(mul(I,g),D),add(mul(I,g),D)
    n = [[c,0],[s,0],[0,c/(1-d)],[0,s/(1+d)]]
    R = I[2:]+I[:2]
    A = proj(n)
    B = sub(I,A)
    P = proj(mm(inv(U),n))
    assert mm(B,mm(mm(X,R),A))==mul(I,0)
    assert mm(A,mm(mm(Y,R),B))==mul(I,0)
    m = F(2,3)
    # The affine identity is independent of the observable value of m.
    def func(f,j):
        a,b = mv(mm(inv(U),X),f),mv(mm(inv(V),Y),j)
        Z = add(a,b)
        w = sub(a,mv(P,Z))
        return (prod(f,f)+prod(j,j))/2+m*prod(f,j)-prod(w,mv(D,Z))
    count = 0
    seeds = [mv(A,v)+col(4,0) for v in I]+[col(4,0)+mv(B,v) for v in I]
    for k,v in enumerate(seeds):
        for w in seeds[:k+1]:
            f,j = add(v,w)[:4],add(v,w)[4:]
            h = sub(f,j)
            low = func(f,j)+prod(h,h)/2
            def penalty(x,y):
                return 4*d*d*x*x*y*y/((x*x+y*y)*((g-d)**2*x*x+(g+d)**2*y*y))
            error = (penalty(c,s)*prod(h[:2],h[:2])
                     +penalty(s/(1+d),c/(1-d))*prod(h[2:],h[2:]))
            assert low==prod(h,h)-error and error<=d*d*prod(h,h)/(g*g)
            high = func(sub(f,mv(R,f)),sub(j,mv(R,j)))
            for rho in [F(0),F(1,10),F(1,2),F(99,100),F(1)]:
                C = mul(R,rho)
                F1,J1 = mv(sub(I,C),f),mv(sub(I,C),j)
                y = sub(F1,J1)
                residual = exactsolve(sub(I,C),y)-prod(y,y)/2
                assert residual==(1-rho*rho)*prod(h,h)/2
                assert func(F1,J1)+residual==(1-rho)*low+rho*high
                count += 1
    return dict(d=d,g=g,n=n,tests=count)


if __name__=="__main__":
    algebraic = [algebra(d,g,F(c),F(s)) for d,g in [(F(3,5),F(12,5)),(F(2,3),F(1))]
                 for c,s in [(1,0),(0,1),(1,1),(-5,7),(11,2)]]
    samples = [physical(r,t,g) for g,r,t in product(
        [F("2.385"),F("2.4")],[F(0),F(1,4),F(1,2),F(9,10)],
        [F(0),F(1,200),F(1,10**3),F(1,10**5)])]
    print(sum(v["tests"] for v in algebraic),"interpolations",len(samples),"physical networks")
    assert all(bool(v["aggregation_error"])==bool(v["step"]) for v in samples)
    print(sum(v["aggregation_error"]!=0 for v in samples),"nonzero errors")
    emit("visible_check.json",dict(algebra=algebraic,samples=samples))
