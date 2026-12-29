"""Exact checks for returns after a complete dwell on the other side."""
from itertools import product
from verify import (F, col, trans, mm, mv, prod, diag, inv, opposite, verify,
                    edge_cost, pretty, emit)
from examples import d, a, b
from resonance import construct
from endpoints import resolvent


def green(T,z=0):
    return inv([[z*int(i==j)-x for j,x in enumerate(row)] for i,row in enumerate(T)])


def divide(T,M,w):
    # Split one state on side 1 in two with different stationary weights.
    # All rates into it are shared in a constant proportion, including visible ones.
    f = [0,1,2,2,3]
    p = [1,1,F(1,3),F(2,3),1]
    return ([T[0],[[T[1][x][y]*p[j] if x!=y else T[1][x][x]*int(i==j)
                   for j,y in enumerate(f)] for i,x in enumerate(f)]],
            [[[row[y]*p[j] for j,y in enumerate(f)] for row in M[0]],
              [M[1][i] for i in f]],
            [w[0],[w[1][i]*a for i,a in zip(f,p,strict=True)]])


def case(exponent):
    v = F(1,10**exponent)
    g = d*(1+v*v)/(1-v*v)
    omega = 2*d*v/(1-v*v)
    eps, h, r = g-d, 1+g, 1+g-omega
    u = [eps/100,eps/50]
    z = [u[1],-u[0]]
    model,ind = construct(u,z,F(3,20),h+2,g)
    T,M,w = divide(*model)
    checks = verify(T,M,w,d,g)
    assert checks["n"]==[4,5] and checks["fwd"]==checks["rev"]==[3,3]
    L = [[F(x,2) for x in row] for row in trans(ind)]
    W = [[F(ind[i][j])*(1-(-1)**i*u[j]) for j in range(2)] for i in range(4)]
    U = [[-h,g+d],[g-d,-h]]
    V = [[-h,g-d],[g+d,-h]]
    def cw(s):
        C = mm(mm(M[0],green(T[1],s)),M[1])
        D = mm(mm(diag([a,b]),green(V,s)),diag([b,a]))
        assert mm(mm(L,C),W)==D
        rev = mm(mm(opposite(M[1],w[1],w[0]),green(opposite(T[1],w[1],w[1]),s)),
                 opposite(M[0],w[0],w[1]))
        assert rev==opposite(C,w[0],w[0])
        return C,D
    C,D = cw(0)
    assert D[0][1]==a*a*eps/(r*(h+omega)) and D[1][0]==b*b*(g+d)/(r*(h+omega))
    assert mv(C,col(4))==mv(M[0],col(5))
    assert mv(trans(mm(M[0],green(T[1]))),w[0])==w[1]
    levels = [2,10**(exponent//2),10**exponent]
    tests = 0
    for s in [F(0),F(1,3),F(2),F(99)]:
        X,Y = cw(s)
        for J,K in product(levels, repeat=2):
            p = mv(trans(resolvent(T[0],r,J)),w[0])
            q = mv(resolvent(T[0],r,K),col(4))
            l = mv(trans(resolvent(U,r,J)),col(2,F(1,2)))
            t = mv(resolvent(U,r,K),col(2))
            assert sum(p)==sum(l) and prod(w[0],q)==sum(t)/2
            assert prod(p,mv(X,q))==prod(l,mv(Y,t))
            tests += 1
    # Directed stationary frequencies of all possible returns sum to 1/2.
    B = mm(diag([t/2 for t in w[0]]),C)
    assert sum(map(sum,B))==F(1,2)
    def cost(edges):
        return tuple(map(sum,zip(*(edge_cost(x,y) for x,y in edges))))
    lo,hi = cost((B[i][j],B[j][i]) for i in range(4) for j in range(i))
    vis = [(w[0][i]*M[0][i][j]/2, w[1][j]*M[1][j][i]/2)
           for i in range(4) for j in range(5)]
    hid = [(w[1][i]*T[1][i][j]/2,w[1][j]*T[1][j][i]/2)
           for i in range(5) for j in range(i)]
    l,h1 = cost(vis+hid)
    assert hi < l and lo > 0
    return dict(v=v, eps=eps, model=checks, left_to_right=D[0][1],
                right_to_left=D[1][0], return_cost=pretty(lo,hi),
                path_cost=pretty(l,h1), levels=levels, word_checks=tests)


if __name__=="__main__":
    results = [case(i) for i in (2,4,8,16)]
    print([(p["v"],p["return_cost"],p["path_cost"]) for p in results])
    emit("return_check.json",results)
