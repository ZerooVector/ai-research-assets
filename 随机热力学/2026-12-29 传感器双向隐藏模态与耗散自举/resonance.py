"""Two critical components with a shared secondary root. Exact test of aggregation."""
from verify import F, col, inv, mm, trans, prod, mv, exact_sample, emit
from examples import d, g, h, s2, a, b


def construct(u, z, k, damp, drive=g):
    H = 1+drive
    assert prod(u, z) == 0
    p = [F(1, 2)]*2
    L = [[1, 0], [1, 0], [0, 1], [0, 1]]
    W = [[F(L[i][j])*(1-(-1)**i*u[j]) for j in range(2)] for i in range(4)]
    V = [[F(L[i][j])*(-1)**i for j in range(2)] for i in range(4)]
    S = [r+t for r, t in zip(W, V)]
    R = inv(S)
    w = mv(trans(R), p+z)
    T,P = [],[]
    for x,y in [(a,b),(b,a)]:
        B = [[-H,H-x],[H-y,-H]]
        U = [r+[(damp-k)*v for v in z] for r in B]
        for i in range(2):
            U.append([u[i]*(damp-k)*v for v in p]+[-damp*int(i==j) for j in range(2)])
        D = [[F(v)*int(i==j) for j in range(4)] for i,v in enumerate([x,y,k,k])]
        T.append(mm(mm(S, U),R))
        P.append(mm(mm(S, D),R))
    return (T,P,[w,w]), L


def defect(model,L):
    T,P,weights = model
    K = [[c*a/prod(row,weights[0]) for c,a in zip(row, weights[0])] for row in trans(L)]
    R = [mm(mm(K,A),L) for A in P]
    t = [mm(mm(K,A),L) for A in T]
    p = mv(trans(L),weights[0])
    val = prod(p, mv(mm(*R),col(2)))
    return dict(conditional=p, visible=R, silent=t, two_switch=val,
                reference=s2, difference=val-s2)


def run():
    k = F(3,20)
    u = [F(1,100), F(1,50)]
    z = [F(1,50), F(-1,100)]
    model, L = construct(u,z,k,h+2)
    info = exact_sample("resonance", *model, d, g)
    info["secondary"] = k*k/s2
    info["aggregation"] = defect(model,L)
    assert info["checks"]["fwd"] == info["checks"]["rev"] == [3,3]
    assert info["aggregation"]["difference"] == F(29,499999920)
    for mat in (mm(*model[1]), mm(*model[1][::-1])):
        for j in (0,2):
            assert mat[j][j]+mat[j+1][j+1] == s2+k*k
            assert mat[j][j]*mat[j+1][j+1]-mat[j+1][j]*mat[j][j+1] == s2*k*k
    assert all(v>0 for p in model[1] for i,row in enumerate(p) for j,v in enumerate(row) if i//2 == j//2)
    assert all(v==0 for p in model[1] for i,row in enumerate(p) for j,v in enumerate(row) if i//2 != j//2)
    print(info["checks"], info["aggregation"])
    emit("resonance.json",info)


if __name__ == "__main__":
    run()
