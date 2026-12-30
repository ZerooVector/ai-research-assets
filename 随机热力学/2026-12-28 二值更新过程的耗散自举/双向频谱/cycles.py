"""Exact asymmetric killed chains. All computations use fractions."""
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path
import json
import sys
FILE = Path(__file__).with_suffix(".json")


def dot(x,y):
    assert len(x)==len(y)
    return sum(t*w for t,w in zip(x,y))


def trans(A):
    return list(map(list,zip(*A)))


def apply(A,x):
    return [dot(row,x) for row in A]


def mm(A,B):
    return [[dot(row,col) for col in trans(B)] for row in A]


def add(x,y,s=Q(1)):
    return [v+s*w for v,w in zip(x,y)]


def scale(v,k):
    return [x*k for x in v]


def solve(A,y):
    n=len(A)
    B=[row[:]+[t] for row,t in zip(A,y)]
    for i in range(n):
        B[i]=scale(B[i],1/B[i][i])
        for j in range(n):
            if i!=j:
                B[j]=add(B[j],B[i],-B[j][i])
    x = [row[-1] for row in B]
    assert apply(A,x)==y
    return x


def shift(M,k,c=Q(1)):
    return [[k*(i==j)+v*c for j,v in enumerate(row)] for i,row in enumerate(M)]


def sample(a,seed):
    # M=-S in an orthogonal Hadamard basis. The first two modes carry
    # the observed law. Column 3 and row 4 isolate opposite invisible modes.
    H = [[Q(1-2*((i & j).bit_count()%2)) for j in range(4)] for i in range(4)]
    c = Q(seed,16)
    T = [[Q(1),a,Q(0),a*a*(1+c)],
         [-a,Q(4),Q(0),-a*c],
         [a*a*(1-c),a*(1+c),4+c,Q(1,8)],
         [Q(0),Q(0),Q(0),4-c]]
    M = [scale(t,Q(1,4)) for t in mm(mm(H,T),H)]
    assert mm(mm(H,M),H)==[scale(t,4) for t in T]
    assert all(M[i][j]<0 for i in range(4) for j in range(4) if i!=j)
    ones=[Q(1)]*4
    t=apply(M,ones)
    r=apply(trans(M),ones)
    assert min(t+r)>0 and sum(t)==sum(r)==4 and dot(t,r)==4*(1-a*a)
    loops=[]
    for i,j,k in combinations(range(4),3):
        ratio=M[i][j]*M[j][k]*M[k][i]/(M[j][i]*M[k][j]*M[i][k])
        loops.append(ratio)
    assert any(q!=1 for q in loops)
    lam=a-1
    discounts = [lam,Q(0)]+[z/a for z in [Q(1,7),Q(2),Q(5),Q(32)]]

    def coord(G,s):
        d=(s+4)/a
        B=shift(G,s)
        v=solve(B,ones)
        assert sum(v)/4==(s+4)/((s+1)*(s+4)+a*a)
        x=add(scale(v,(s+1)*d+a),ones,-d)
        assert sum(x)==0
        assert apply(B,x)==add(scale(ones,a+d),apply(G,ones),-d)
        return x

    X,Y=[[coord(G,s) for s in discounts] for G in [M,trans(M)]]
    assert X[0]!=X[-1] and Y[0]!=Y[-1]
    assert all(dot(x,y)==-4 for x,y in product(X,Y))
    hats = [Q(1,7),Q(2),Q(5),Q(32)]
    filters=[]
    for G,h,V in [(M,t,X),(trans(M),r,Y)]:
        hs=add(add(h,ones,-1),V[0],a)
        f=[]
        for i,j in combinations(range(len(hats)),2):
            u,v=hats[i],hats[j]
            L,R=shift(G,u,a),shift(G,v,a)
            w=add(scale(solve(L,hs),u-a*lam),solve(R,hs),-(v-a*lam))
            diff=scale(add(V[i+2],V[j+2],-1),-a)
            assert w==diff and any(w)
            assert w==scale(solve(R,solve(L,apply(shift(G,lam),hs))),a*(u-v))
            f.append(w)
        filters.append(f)
    assert all(dot(x,y)==0 for x,y in product(*filters))

    # Pointwise drift, endpoint terms, symmetrized quadratic form.
    z=X[0]
    d=1+3/a
    drift=add(add(scale(z,lam),ones,-d-a),[u*(x+d) for u,x in zip(t,z)])
    b=2*a/(3-2*a)
    phi=[-b/(1+b*(1+max(-1,min(1,x)))) for x in z]
    assert all(abs(x)<3 for x in z)
    assert max(z)>1 or min(z)<-1
    f=[Q(2),Q(0),Q(7,3),Q(1)]
    Qs=add(add([w*u for w,u in zip(phi,drift)],r,-1),t)
    sum_edge=Q(0)
    energy=Q(0)
    for i,j in combinations(range(4),2):
        if z[i]>z[j]:
            i,j=j,i
        P,N=-M[i][j]/4,-M[j][i]/4
        h=z[j]-z[i]
        I=P-N
        sum_edge+=f[j]*(I-phi[j]*N*h)-f[i]*(I-phi[i]*P*h)
        energy+=(P+N)/2*(f[j]-f[i])**2
    assert dot(f,Qs)/4==sum_edge
    assert dot(f,apply(M,f))/4==energy+sum((x+y)*u*u for x,y,u in zip(r,t,f))/8
    for l in sorted(z)[:-1]:
        W,net=0,0
        for i,j in product(range(4),repeat=2):
            if z[i]<=l<z[j]:
                P,N=-M[i][j]/4,-M[j][i]/4
                W+=P*(z[j]-l)+N*(l-z[i])
                net+=P-N
        ids=[i for i,x in enumerate(z) if x>l]
        assert net==sum(t[i]-r[i] for i in ids)/4
        assert W==sum(-(lam+r[i])*z[i]+d*(1-t[i])+a+l*(r[i]-t[i]) for i in ids)/4
    return dict(a=str(a),seed=seed,minus_S=[list(map(str,w)) for w in M],
                triangular_ratios=list(map(str,loops)),x=list(map(str,z)),y=list(map(str,Y[0])),
                incoming=list(map(str,r)),exit=list(map(str,t)),cross_checks=36,
                filter_checks=36,edge_sum=str(sum_edge),internal_energy=str(energy))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use no options or --write.")
    data=[sample(Q(1,denom),s) for denom in (16,100,10000,10**8) for s in (-2,1,3)]
    if sys.argv[1:]:
        FILE.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(FILE.read_bytes())
    print(len(data),"cyclic models",sum(z["filter_checks"] for z in data),"mixed filter checks")
