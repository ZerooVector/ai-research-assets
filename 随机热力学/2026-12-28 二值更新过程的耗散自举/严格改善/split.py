"""Exact Taylor coefficients of the cost and transfer of overlapping split tests."""
from collections import defaultdict
from fractions import Fraction as Q
import json
import sys
from budget import retain
from rational import (zeros,eye,dot,act,mul,transpose,plus,scale,outer,
                      block,vec,times,inv,decimals)

# Matrix, column and scalar triples store coefficients in ascending powers.
def inverse(H):
    A=inv(H[0])
    B=scale(-1,mul(A,mul(H[1],A)))
    C=scale(-1,mul(A,plus(mul(H[2],A),mul(H[1],B))))
    return [A,B,C]


def apply(H,x):
    return [vec(*(act(H[j],x[i-j]) for j in range(i+1))) for i in range(3)]


def coeff(y,x):
    return [sum(dot(y[j],x[i-j]) for j in range(i+1)) for i in range(3)]


def grab(y,i):
    return [v[i] for v in y]


def prod(x,y):
    return [sum(x[j]*y[i-j] for j in range(i+1)) for i in range(3)]


def factor(v):
    assert v>0
    p=2
    while v>1:
        if p*p>v:
            p=v
        while v%p==0:
            v//=p
            yield p
        p+=1


def entropy(U,V,x,y,ans):
    # (U*x - V*y)*log(x/y), with the constant logs recorded symbolically.
    if x[0]==0:
        assert y[0]==x[1]==y[1]==0
        if x[2]==0:
            assert y[2]==0
            return
        w=x[2]/y[2]
        delta=[Q(0),Q(0),U[0]*x[2]-V[0]*y[2]]
        poly=[Q(0)]*3
    else:
        assert y[0]>0 and x[0]>0
        w=x[0]/y[0]
        delta=vec(prod(U,x),times(-1,prod(V,y)))
        def tail(a):
            t=a[1]/a[0]
            return [0,t,a[2]/a[0]-t*t/2]
        poly=prod(delta,vec(tail(x),times(-1,tail(y))))
    for i in range(3):
        ans[i][1]+=poly[i]
        for p in factor(w.numerator):
            ans[i][p]+=delta[i]
        for p in factor(w.denominator):
            ans[i][p]-=delta[i]


def physical(S,X,Y):
    H=inverse([scale(-1,A) for A in S])
    a=apply(H,X)
    b=apply([transpose(A) for A in H],Y)
    assert min(a[0]+b[0])>0
    for i,row in enumerate(S[0]):
        assert row[i]<0
        assert all(i==j or x>=0 for j,x in enumerate(row))
        assert all(i==j or bool(x)==bool(S[0][j][i]) for j,x in enumerate(row))
    assert all(t>=0 for t in X[0]+Y[0])
    ans=[defaultdict(Q) for _ in range(3)]
    n=len(a[0])
    for i in range(n):
        entropy(grab(a,i),grab(b,i),grab(Y,i),grab(X,i),ans)
        for j in range(i):
            x=[A[i][j] for A in S]
            y=[A[j][i] for A in S]
            entropy(prod(grab(b,i),grab(a,j)),prod(grab(b,j),grab(a,i)),x,y,ans)
    return [{k:v for k,v in sorted(level.items()) if v} for level in ans]


def response(S,X,Y,z):
    T=[scale(-1,M) for M in S]
    T[0]=plus(T[0],scale(z,eye(len(T[0]))))
    return coeff(Y,apply(inverse(T),X))


def embed(selected,wrong=False):
    # Unit aggregate and three rational Walsh contrasts at each interior site.
    t=Q(1,2)
    U=zeros(10,4)
    U[0][0]=U[-1][-1]=Q(1)
    V=[]
    for i in (1,2):
        for j in range(4):
            U[j+4*i-3][i]=t
        for pattern in ([1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]):
            V.append(([Q(0)]*(4*i-3))+times(t,pattern)+[Q(0)]*(9-4*i))
    U=[list(map(Q,x)) for x in U]
    assert mul(transpose(U),U)==eye(4) and mul(V,transpose(V))==eye(6)
    assert mul(V,U)==zeros(6,4)
    # The path has unequal forward/backward ratios and a missing cut at 3.
    B=[[-9,4,0,0],[1,-8,1,0],[0,4,-10,4],[0,0,1,-7]]
    X=[2,1,3,0]
    Y=[1,3,1,0]
    def lift(B):
        return mul(U,mul(B,transpose(U)))
    S=lift(B)
    freqs=[42,44,47,42,44,48]
    for w,h in zip(V,freqs,strict=True):
        S=plus(S,scale(-h,outer(w,w)))
    for i,tau in [(0,Q(1,200)),(1,Q(1,300))]:
        S=plus(S,scale(tau/2,outer(V[i],V[i+3])),scale(tau*2,outer(V[i+3],V[i])))
    extra=zeros(10,10)
    x1=[Q(0)]*10
    y1=[Q(0)]*10
    allocation=[0,1,2,0,1,3]
    # Different external directions act on the same two physical edge sets.
    for i,u in enumerate(V):
        if allocation[i] not in selected:
            continue
        f=Q((-1)**i*(i+1),3)
        j=0 if i<3 else 3
        v=transpose(U)[j]
        c=1 if j==0 else 2
        g=f*B[c][j]/B[j][c]
        extra=plus(extra,scale(f,outer(v,u)),scale(g,outer(u,v)))
        x1=vec(x1,times(Q(i+2,freqs[i]),u))
        y1=vec(y1,times(Q(3-i,freqs[i]),u))
    if wrong:
        # Violates orthogonality of input directions deliberately.
        x1=vec(x1,times(Q(1,33),V[1]))
    S2=zeros(4,4)
    X2=[Q(0)]*4
    Y2=[Q(0)]*4
    if 4 in selected:
        S2[0][3],S2[3][0]=Q(1,7),Q(3,11)
        S2[1][2]=Q(1,4)
        S2[1][1]=Q(-3,5)
        X2[3],Y2[3]=Q(1,7),Q(2,13)
        X2[1]=Q(-1,2)
    return ([S,extra,lift(S2)],[act(U,X),x1,act(U,X2)],
            [act(U,Y),y1,act(U,Y2)])


def check():
    tests=[embed([i]) for i in range(5)]
    alltests=embed(range(5))
    invalid=embed(range(5),True)
    base=embed([])
    costs=[physical(*e) for e in tests]
    full=physical(*alltests)
    combined=defaultdict(Q)
    for term in costs:
        assert term[0]==full[0] and not term[1]
        for k,v in term[2].items():
            combined[k]+=v
    assert full[2]=={k:v for k,v in combined.items() if v} and not full[1]
    assert physical(*invalid)[2]!=full[2]
    assert not any(physical(*base)[1:])
    # det(zI-S0)^3 is a common denominator. The degree of the
    # second-order numerator is strictly less than 3*10.
    responses=[]
    for z in range(30):
        r=response(*alltests,z)
        singles=[response(*e,z) for e in tests]
        assert all(t[0]==r[0] and t[1]==0 for t in singles)
        assert r[1]==0 and r[2]==sum(t[2] for t in singles)
        responses.append(r[2])
    assert response(*invalid,0)[2]!=responses[0]
    # Opposite missing-pair increments: separate costs sum to 2 log(2),
    # while combining the two increments gives exactly zero.
    def opened(x,y):
        a=[defaultdict(Q) for _ in range(3)]
        z=[Q(1),0,0]
        entropy(z,z,[0,0,Q(x)],[0,0,Q(y)],a)
        return {k:v for k,v in a[2].items() if v}
    assert opened(2,1)==opened(1,2)=={2:1} and not opened(3,3)
    return decimals(dict(opened=[opened(2,1),opened(1,2),opened(3,3)],
        terms=costs,combined=full,second_orders=responses,
        failed_cross_term=physical(*invalid)[2],trial_count=len(tests)))


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise SystemExit("python -B split.py [--write]")
    out=check()
    retain("split.json",json.dumps(out,indent=1)+"\n",bool(sys.argv[1:]))
    print(len(out["second_orders"]),"exact transfer evaluations")
