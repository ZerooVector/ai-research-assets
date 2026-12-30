"""Lossless elimination, reinvestment, exact entropy repair and a lossy merge control."""
from common import Q,ROOT,emit,shown,check_flow,transition,poisson,box,exp_bounds
from grid import entropy
from chords import chain


def zero(n):
    return [[Q(0) for j in range(n)] for i in range(n)]


def eliminate(F,z):
    n=len(F);g=sum(F[z])
    assert g>0
    A=[[F[i][j] if i!=z and j!=z else Q(0) for j in range(n)] for i in range(n)]
    virt=zero(n);changed=[]
    for i in range(n):
        for j in range(n):
            v=F[i][z]*F[z][j]/g
            virt[i][j]=v
            if i!=j:
                if i<j and v and F[i][j] and F[i][j]*F[j][z]*F[z][i]!=F[j][i]*F[i][z]*F[z][j]:
                    changed.append((i,j))
                A[i][j]+=v
    assert sum(map(sum,A))==sum(map(sum,F))-g-sum(virt[i][i] for i in range(n))
    return A,virt,changed


def split(A,a,d):
    # state 0 -> copies 0,3 ; bias incoming from 1
    X=zero(4)
    for i in range(3):
        for j in range(3):
            for s in ([0,3] if i==0 else [i]):
                for t in ([0,3] if j==0 else [j]):
                    X[s][t]=A[i][j]/(2 if 0 in (i,j) else 1)
    X[0][3]=a+d/2;X[3][0]=a-d/2
    X[1][0]+=d;X[1][3]-=d
    assert X[1][0]+X[1][3]==A[1][0]
    assert X[3][1:3]==X[0][1:3]==[v/2 for v in A[0][1:]]
    return X


def mix(X,l):
    return [[a+l*(b-a)/2 for a,b in zip(r,c)] for r,c in zip(X,zip(*X))]


def movie(X,p,lam,K):
    v=transition(X,p,Q(1),lam)
    pts=list(chain(v,p,K));w,tail=poisson(lam,K)
    a=sum(x*y[0] for x,y in zip(w,pts))
    return a,a+(1-sum(w))


def sample(delta,original,p,base):
    X=split(original,Q(1,16),delta)
    check_flow(X,p,Q(5,8))
    l,h=entropy(original);a,b=entropy(X)
    assert a>h
    r=max(sum(X[i])/p[i] for i in [0,3])
    gain=exp_bounds(-r)[0]*delta
    uncorrected=movie(X,p,Q(3,2),19)
    assert base[0]-uncorrected[1]>gain
    u=Q(0);v=Q(1)
    for _ in range(46):
        z=(u+v)/2
        lo,hi=entropy(mix(X,z))
        if lo>h:u=z
        else:
            assert hi<l
            v=z
    assert entropy(mix(X,u))[0]>h and entropy(mix(X,v))[1]<l
    Y=mix(X,(u+v)/2)
    check_flow(Y,p,Q(5,8))
    e,f=movie(Y,p,Q(3,2),19)
    slope=sum(abs(i-j) for r,c in zip(X,zip(*X)) for i,j in zip(r,c))/2
    pen=(v-u)*slope
    corrected=e-pen,f+pen
    gain_low=gain-2*v*slope
    assert base[0]>corrected[1]
    return {"delta":delta,"split_flow":X,"p":p,
            "entropy_before_correction":shown(a,b,15),"single_tie_B_gain_floor":shown(gain,gain,14)[0],
            "mix":[u,v],"slope":slope,"transfer_budget_B_cap":shown(0,pen,18)[1],
            "tie_minus_coupling_floor":shown(gain_low,gain_low,14)[0],
            "uncorrected":box(uncorrected),"corrected":box(corrected),
            "B_gain":shown(base[0]-corrected[1],base[1]-corrected[0],13)}


def tests():
    F=zero(4)
    for i in range(3):
        j=(i+1)%3
        F[i][j],F[j][i]=Q(1,8),Q(1,24)
    F[0][3]=F[3][0]=Q(1,16)
    p=[Q(1,3)]*3+[Q(0)]
    check_flow(F,p,Q(5,8))
    A,virt,c=eliminate(F,3)
    assert not c and virt[0][0]==Q(1,16)
    A=[r[:3] for r in A[:3]]
    assert entropy(F)==entropy(A)
    check_flow(A,p[:3],Q(1,2))
    base=movie(A,p[:3],Q(1,2),19)
    pp=[Q(1,6),Q(1,3),Q(1,3),Q(1,6)]
    rows=[sample(Q(1,2**k),A,pp,base) for k in (7,10,14)]
    assert Q(rows[-1]["tie_minus_coupling_floor"])>0

    # Subdivide 0 -> 1 with 1/4 vs 1/12. Correct virtual flows are 3/16,1/48.
    # Use balanced mixed orientations along the other two edges.
    X=zero(4)
    for i,j in [(0,3),(3,1),(1,2),(2,0)]:
        X[i][j],X[j][i]=Q(1,4),Q(1,12)
    check_flow(X,p,Q(4,3))
    Y,V,c=eliminate(X,3)
    assert not c and V[0][1]==Q(3,16) and V[1][0]==Q(1,48)
    check_flow(Y,p,sum(map(sum,Y)))
    assert Y[0][1]*X[3][0]*X[1][3]==Y[1][0]*X[0][3]*X[3][1]
    assert max(entropy(X)[0],entropy(Y)[0])<=min(entropy(X)[1],entropy(Y)[1])
    # Add a zero-affinity direct edge on the same pair.
    Z=[r[:] for r in X];Z[0][1]=Z[1][0]=Q(1,16)
    C,VC,c=eliminate(Z,3)
    assert c==[(0,1)] and V==VC
    check_flow(C,p,sum(map(sum,C)))
    gap=entropy(Z)[0]-entropy(C)[1]
    assert gap>Q(1,10)
    # Even a single detected event on this pair can distinguish a contrary direct mark.
    # New direct flow 0->1 below its reverse; route via 3 has the opposite bias.
    G=[r[:] for r in X]
    G[0][1]=Q(1,32);G[1][0]=Q(3,32)
    for i,j in [(1,2),(2,0)]:G[i][j]-=Q(1,16)
    check_flow(G,p,sum(map(sum,G)))
    Dg,Vg,c=eliminate(G,3)
    assert c==[(0,1)] and Vg==VC and Dg[0][1]>Dg[1][0]
    r=max(sum(Dg[i])/p[i] for i in [0,1])
    delta=exp_bounds(-r)[0]*(G[1][0]-G[0][1])*2
    return {"boundary":{"W":F,"p":p,"Sigma":shown(*entropy(F),16),"K":19,"baseline":box(base),
                        "split_and_restore":rows},
            "degree_two":{"W":X,"virtual":V,"W_reduced":Y,"activity_after":sum(map(sum,Y)),
                          "Sigma":shown(*entropy(X),16)},
            "mismatch":{"W":Z,"collapsed":C,"entropy_loss_floor":shown(gap,gap,14)[0]},
            "opposite_sign":{"W":G,"collapsed":Dg,"B_loss_floor":shown(delta,delta,14)[0]}}


if __name__=="__main__":
    emit("boundary.json",tests())
