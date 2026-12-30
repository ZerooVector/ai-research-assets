"""A complete small radial net and an extreme edge test. No floating point."""
from common import Q,emit,mass_grid,check_flow,poisson,box,transition,shown,ROOT
from chords import chain,literal
from math import comb
from itertools import product,combinations
from functools import lru_cache


@lru_cache(4096)
def unitlog(a):
    assert 1<=a<=2
    z=(a-1)/(a+1);r=z**2
    m=2*z;s=Q(0)
    for i in range(18):
        s+=m/(2*i+1);m*=r
    return s,s+m/(37*(1-r))


@lru_cache(8192)
def lg(a):
    assert a>=1
    k=max(0,a.numerator.bit_length()-a.denominator.bit_length()-1)
    a/=1<<k
    if a>2:a/=2;k+=1
    b,c=unitlog(Q(2));l,h=unitlog(a)
    return l+k*b,h+k*c


def direction(z,n,M):
    E=list(combinations(range(n),2));co=list(combinations(range(1,n),2))
    d=n*(n-2);g=len(co)
    assert len(z)==d and max(map(abs,z))==M
    h=[Q(a,M) for a in z[:len(E)-1]];h.append(-sum(h))
    J=[[Q(0)]*n for _ in range(n)]
    for k,(i,j) in enumerate(co):
        t=Q(z[-g+k],M)+Q(2**k,M*2**(g+1))
        for a,b in ((i,j),(j,0),(0,i)):
            J[a][b]+=t;J[b][a]-=t
    Y=[[Q(0)]*n for _ in range(n)]
    for (i,j),v in zip(E,h):
        assert J[i][j]
        Y[i][j]=(v+J[i][j])/2;Y[j][i]=(v-J[i][j])/2
    assert not any(map(sum,J)) and sum(map(sum,Y))==0
    a=-min(map(min,Y));D=n*(n-1)
    A=[[((i!=j)+v/a)/D for j,v in enumerate(row)] for i,row in enumerate(Y)]
    assert min(map(min,A))==0 and sum(map(sum,A))==1
    assert any(not A[i][j] or not A[j][i] for i,j in E)
    assert all(A[i][j]!=A[j][i] for i,j in E)
    return A


def entropy(F):
    n=len(F);lo=hi=Q(0)
    for i,j in combinations(range(n),2):
        s,t=sorted([F[i][j],F[j][i]])
        if s==t:continue
        a,b=lg(t/s)
        lo+=(t-s)*a;hi+=(t-s)*b
    return lo,hi


def center(A,t):
    n=len(A);u=Q(1,n*(n-1))
    F=[[u*(1-t)+v*t if i!=j else Q(0) for j,v in enumerate(row)] for i,row in enumerate(A)]
    assert min(F[i][j] for i in range(n) for j in range(n) if i!=j)>0
    return F


def crossing(A,m,bits):
    a=Q(0);b=Q(1);alpha=Q(1,2**bits)
    for _ in range(bits):
        z=(a+b)/2
        l,h=entropy(center(A,z))
        if h<m:a=z
        elif l>m:b=z
        else:
            assert h-l<=m*alpha
            return z,z-alpha,z+alpha
    return (a+b)/2,a,b


def net(n,M,L,m,x,K,bits):
    d=n*(n-2);D=n*(n-1)
    masses=list(mass_grid(n,L));nq=0
    lam=x*L;assert isinstance(lam,Q)
    w,tail=poisson(lam,K)
    rows=[];tested=0
    for z in product(range(-M,M+1),repeat=d):
        if max(map(abs,z))!=M:continue
        nq+=1
        A=direction(z,n,M)
        t,a,b=crossing(A,m,bits);F=center(A,t)
        for p in masses:
            tested+=1
            check_flow(F,p)
            tmat=transition(F,p,x,lam)
            data=list(chain(tmat,p,K))
            if tested==1 or tested==8:
                eq=list(literal(tmat,p,5))
                assert eq==[u for u,v in data[:len(eq)]]
            first=sum(c*v for c,(v,l) in zip(w,data))
            rad=4*x*max(t-a,b-t)
            lo=first-rad;hi=first+(1-sum(w))+rad
            rows.append((lo,hi,z,p,a,b,t,[v for u,v in data]))
    assert nq==(2*M+1)**d-(2*M-1)**d
    assert tested==nq*comb(L-1,n-1)
    lo=min(t[0] for t in rows);winner=min(rows,key=lambda t:t[1])
    _,hi,z,p,a,b,t,k=winner
    c=2*(D//2-1)+3*(D//2-n+1)
    r=min(Q(1,2),m/4)/D
    gap=3*x*c*(1+2/r)/M+Q(3*n,2*L)*(1+Q(22,7)*n)
    return {"N":n,"M":M,"L":L,"m":m,"x":x,"K":K,"bits":bits,
            "count":tested,"directions":nq,"n_mass":len(masses),
            "min_on_list":box((lo,hi)),"winning_upper":{"z":z,"mass":p,
            "root":[a,b],"proxy":t,"groups":k},"tail_cap":shown(0,tail,18)[1],
            "raw_mesh_penalty":gap,"B_global_with_trivial_floor":box((max(Q(0),lo-gap),hi)),
            "entries":[[r[2],r[3],*shown(r[0],r[1],10)] for r in rows]}


def extreme():
    n=4;M=7
    z=[1,-7,4,5,-4,2,3,-1];A=direction(z,n,M);x=Q(4)
    out=[]
    for m in map(Q,[1,10,1000]):
        t,a,b=crossing(A,m,34);F=center(A,t)
        check_flow(F,[Q(1,4)]*4)
        l,h=entropy(F)
        out.append({"m":m,"bracket":[a,b],"proxy":t,"proxy_S":shown(l,h,18),
                    "min_proxy":min(F[i][j] for i in range(n) for j in range(n) if i!=j),
                    "B_proxy_error_cap":4*x*max(t-a,b-t)})
    assert out[-1]["bracket"][1]==1
    return {"N":n,"M":M,"z":z,"endpoint":A,"samples":out}


def direct():
    F=[[Q(0) for i in range(4)] for _ in range(4)]
    for i,j in combinations(range(4),2):F[i][j]=F[j][i]=Q(1,12)
    for k,path in enumerate([(1,2,0),(2,3,0),(3,1,0)]):
        for i,j in zip(path,path[1:]+path[:1]):
            F[i][j]+=Q(k+1,100);F[j][i]-=Q(k+1,100)
    p=[Q(i,10) for i in range(1,5)]
    check_flow(F,p)
    A=transition(F,p,Q(1),Q(3));s=list(chain(A,p,7));l=list(literal(A,p,7))
    assert l==[u for u,v in s]
    return {"flow":F,"p":p,"x":"1","lambda":"3",
            "overlap_by_jump":l,"groups":[v for u,v in s],
            "words":[4**(k+1) for k in range(len(s))]}


if __name__=="__main__":
    a=net(3,1,5,Q(1),Q(1,2),18,24)
    print(a["count"],a["min_on_list"],flush=True)
    emit("grid.json",{"net":a,"extreme":extreme(),"four":direct()})
