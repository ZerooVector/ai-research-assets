"""Proven enclosures for simple graphs with a common half-entropy unit."""
from common import Q,ROOT,emit,shown,json,ceil,poisson,box
from functools import lru_cache

U=1<<160
BITS=80
W=1<<BITS
B=1<<(2*BITS+8)
BASE={4:Q("0.107459912143851058065"),5:Q("0.105768237954235523115"),7:Q("0.105157845067903986947")}


@lru_cache(112)
def exponential(x):
    """exp(x)*U by positive Taylor recursion and a geometric remainder."""
    assert 0<=x<=6
    u,v=x.as_integer_ratio()
    a=b=s=t=U
    for k in range(1,103):
        a=a*u//(v*k)
        b=(b*u+v*k-1)//(v*k)
        s+=a
        t+=b
    return s,t+ceil(b*x/(103-x))


def coth(t):
    a,b=exponential(2*t)
    assert a>U
    return U+2*U*U//(b-U),U+ceil(Q(2*U*U,a-U))


def solve(scores,j):
    m=max(scores)
    def bounds(z):
        return [coth(z*l/m) for l in scores]

    def eq(z):
        tab=bounds(z)
        a=sum(t*w for t,w in zip(scores,j))*z/m
        l,r=coth(Q(1))
        return tuple(a*c-sum(w*p[k] for w,p in zip(j,tab))
                     for c,k in [(l,1),(r,0)])

    a=Q(1,4);b=Q(2)
    assert eq(a)[1]<0<eq(b)[0]
    for _ in range(101):
        z=(a+b)/2
        l,r=eq(z)
        if r<0:a=z
        else:
            assert l>0
            b=z
    assert eq(a)[1]<0<eq(b)[0]
    return (a,b),[(x[0],y[1]) for x,y in zip(bounds(b),bounds(a))]


def edges(n):
    if n==4:return [(0,1),(0,2),(1,2),(1,3),(2,3),(3,0)]
    return [(i,(i+k)%n) for i in range(n) for k in range(1,n//2+1)]


def matrix(d):
    n=d["n"];j=d["current"];s=d["score"];w=d["weight"]
    scale=Q(d["scale"])
    E=edges(n)
    assert n in (4,5,7) and len(j)==len(s)==len(E) and len(w)==n
    assert min(j+s+w)>0 and all(type(z) is int for z in j+s+w)
    assert len({tuple(sorted(a)) for a in E})==n*(n-1)//2
    bal=[0]*n
    for (a,b),v in zip(E,j):
        bal[a]+=v;bal[b]-=v
    assert not any(bal)
    (alpha,beta),cs=solve(s,j)
    low=[[0]*n for i in range(n)];hi=[[0]*n for i in range(n)]
    score=[[0]*n for i in range(n)]
    for (a,b),v,t,(l,h) in zip(E,j,s,cs):
        assert U<l<=h
        low[a][b]=v*(l+U);hi[a][b]=v*(h+U)
        low[b][a]=v*(l-U);hi[b][a]=v*(h-U)
        score[a][b]=t;score[b][a]=-t
    f,g=list(map(sum,low)),list(map(sum,hi))
    h1,h2=sum(f),sum(g)
    u,v=sum(a*b for a,b in zip(f,w)),sum(a*b for a,b in zip(g,w))
    p=[];A=[];ranges=[];rate=[]
    for i in range(n):
        a=Q(f[i]*w[i],v);b=Q(g[i]*w[i],u)
        ranges.append(shown(a,b,18));p.append(int(W*a))
        r1=Q(u,h2*w[i]);r2=Q(v,h1*w[i])
        assert 0<r1<=r2<scale
        rate.append(shown(4*r1,4*r2,18))
        row=[int(Q(W*z,g[i])*r1/scale) for z in low[i]]
        row[i]=int(W*(1-r2/scale))
        assert 0<min(row) and W-n<=sum(row)<=W
        A.append(row)
    assert W-n<=sum(p)<=W
    info={"alpha_top":[str(alpha),str(beta)],"unit":shown(alpha/max(s),beta/max(s),26),
          "mass":ranges,"escape":rate,"p_floor":p,"T_floor":A,"max_score":max(s)}
    return p,A,score,info


def packstep(blocks,A,J,k,M):
    # Slot index is signed total score + k*M. Product slots stay below W^2+1.
    n=len(A);a=B.bit_length()-1
    tmp=[sum((blocks[i]*A[i][j])<<(a*(M+J[i][j])) for i in range(n)) for j in range(n)]
    radius=(k+1)*M
    mask=((1<<(a*(2*radius+1)))-1)//(B-1)*(W-1)
    return [(t>>BITS)&mask for t in tmp]


def counts(p,A,J,K):
    n=len(p);M=max(map(max,J));a=B.bit_length()-1
    assert B>W*W and all(sum(r)<=W for r in A) and sum(p)<=W
    assert all(abs(j)<=M for row in J for j in row)
    blocks=p[:];rows=[]
    for k in range(K+1):
        # Unit probability would not fit after masking. Here total < W already at k=0.
        t=k*M*a;S=sum(blocks)
        assert S.bit_length()<=2*t+a
        l=(S&((1<<t)-1))%(B-1)
        z=(S>>t)&(B-1)
        r=(S>>(t+a))%(B-1)
        assert 0<=W-(l+z+r)<=n*(k+1)*(2*k*M+n+1)
        assert (l+z+r)<W
        rows.append([k,l,z,r,W-l-z-r])
        if k<K:blocks=packstep(blocks,A,J,k,M)
    return rows


def replay(d):
    n=d["n"];K=d["cut"]
    p,A,J,info=matrix(d)
    if n==4:
        from chords import scores
        rows=scores(p,A,J,K,W)
    else:rows=counts(p,A,J,K)
    lam=Q(d["scale"])*4
    wt,tail=poisson(lam,K)
    def col(a):
        return sum(Q(row[a],W)*v for row,v in zip(rows,wt))
    neg,tie,pos=map(col,(1,2,3))
    loss=1-neg-tie-pos
    assert 0<loss<tail+Q(1,10**16)
    ans=2*neg+tie,2*neg+tie+2*loss
    assert ans[1]<BASE[n]
    return {"n":n,"rate":lam,"probability_denominator":W,"machine":info,
            "columns":["count","negative","zero","positive","missing"],"rows":rows,
            "poisson_tail_cap":shown(0,tail,21)[1],
            "missing_cap":shown(0,loss,21)[1],"anchor_B_lower":BASE[n],
            "gain_percentage_points_lower":shown(50*(BASE[n]-ans[1]),50*(BASE[n]-ans[1]),12)[0],
            **box(ans)}


if __name__=="__main__":
    out=[]
    for d in json.loads((ROOT/"designs.json").read_bytes()):
        r=replay(d);out.append(r)
        print(r["n"],r["error_percent"],r["gain_percentage_points_lower"],flush=True)
    assert [r["n"] for r in out]==[4,5,7]
    emit("movies.json",out)
