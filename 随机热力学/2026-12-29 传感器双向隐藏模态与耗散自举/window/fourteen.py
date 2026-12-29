"""Six and 77 states. Exact low-order witnesses at the optimized tilt."""
from fractions import Fraction as Q
from math import isqrt
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from mix import solve, bracket, logbox, show
from verify import inv, prod, col, mv, cost_pairs, log_bounds, pretty

if not __debug__:
    raise RuntimeError("do not use -O")

g = Q('2.4')
d = Q('.6')
s = Q('.8')
a,b = 1-d,1+d
r = s*s
h = 1+g
W = g*g-d*d

q = Q('.64154')
n = Q('.05601')
beta = n*W
lam = q-1
B = (2*h+lam)/(1-beta)
K = 2*h-r+beta*r+lam*B
R0 = (B-1)/K
den = 10**23


def approx(x,p,dn):
    """Lower pth root on a rational grid."""
    if p == 2:
        u = isqrt((x*dn**p)//1)
    else:
        u,v = 0,2*dn
        while v>u+1:
            m = (u+v)//2
            if m**p <= x*dn**p:
                u=m
            else:
                v=m
    assert Q(u,dn)**p <= x < Q(u+1,dn)**p
    return Q(u,dn)


def create(x,tau,k):
    scale = 1+Q(".02717")*x
    change = Q(".83296")*x
    l = a*scale*(1-change)/(1+change)
    t = b*scale*(1+change)/(1-change)
    u = (1-tau*l)/(1-tau)
    v = (1-tau*t)/(1-tau)
    # Slightly reduce the target; the final matrices are checked directly.
    m = r*approx((1-tau*scale**k)/(1-tau),k//2,den)-Q(4,den)
    w0 = (1-2*tau)/(2*(1-tau))
    w2 = 1-w0
    center = (u*v-m*(w2-w0))/(2*v*w0)
    low = center-approx(center*center-m*u/v,2,den*den)
    high = (u-w0*low)/w2
    ma = v/(w0/low+w2/high)
    assert abs(ma-m)<Q(1,den)
    plus = [low,l,high]
    minus = [ma/high,t,ma/low]
    p = [Q(1,2)-tau,tau,Q(1,2)]
    masses = [p,p[::-1]]

    def point(mid,p,rv):
        t1=1-tau*mid
        t2=r-tau*mid*rv[1]
        xx=(rv[2]*t1-t2)/(rv[2]-rv[0])
        return [xx/p[0],mid,(t1-xx)/p[2]]

    hi = b+(g-d)*x
    lo = h-W/(h-hi)
    xp = point(lo,p,minus[::-1])
    xm = point(hi,p[::-1],plus[::-1])
    M = [[Q(0)]*6 for _ in range(6)]
    T = [[Q(0)]*6 for _ in range(6)]
    for k0, (ox,ot,fu,rv) in enumerate(((xp,xm,plus,minus),(xm,xp,minus,plus))):
        p = masses[k0]
        j = 3*k0
        acc=lag=Q(0)
        for i in range(3):
            M[j+i][5-j-i] = fu[i]
            if i==2:
                break
            acc+=p[i]*(rv[2-i]-fu[i])
            dist=ox[i+1]-ox[i]
            y=K-lam*(B-ox[i])-(B-ox[i])*fu[i]+beta*fu[i]*(B-ot[2-i])
            fw=(lag+p[i]*y)/dist
            back=fw-acc
            lag=back*dist
            assert min(fw,back,dist)>0
            T[j+i][j+i+1]=fw/p[i]
            T[j+i+1][j+i]=back/p[i+1]
    for i in range(6):
        T[i][i]=-sum(T[i])-sum(M[i])
    return dict(T=T,M=M,pi=[z/2 for row in masses for z in row],
                X=xp+xm,x=x,tau=tau,order=k,scale=scale,base_product=ma)


def audit(src):
    T,M,pi = [src[k] for k in ["T","M","pi"]]
    assert len(pi)==6 and min(pi)>0 and sum(pi)==1
    pairs=[]
    for i in range(6):
        assert len(T[i])==len(M[i])==6 and sum(T[i])+sum(M[i])==0
        assert sum(pi[j]*(T[j][i]+M[j][i]) for j in range(6))==0
        for j in range(6):
            if j==i:
                assert M[i][j]==0 and T[i][i]<0
                continue
            if i//3==j//3:
                assert M[i][j]==0 and (T[i][j]>0 if abs(i-j)==1 else T[i][j]==0)
            else:
                assert T[i][j]==0 and (M[i][j]>0 if i+j==5 else M[i][j]==0)
            if j<i:
                pairs.append((pi[i]*(T[i][j]+M[i][j]),pi[j]*(T[j][i]+M[j][i])))
    sigma=[2*u for u in cost_pairs(pairs)]
    target=[d*u for u in log_bounds(b*(g+d)/(a*(g-d)))]
    L = [[lam*(i==j)-T[i][j]-beta*M[i][j] for j in range(6)] for i in range(6)]
    v = mv(inv(L),col(6))
    assert min(v)>0 and prod(pi,v)==R0
    assert [B-K*y for y in v]==src["X"]
    vec=col(6)
    steps=[]
    for k in range(1,25):
        vec=mv(M,vec)
        val=prod(pi,vec)/s**(k-k%2)
        vals=[prod(pi[:3],vec[:3])*2,prod(pi[3:],vec[3:])*2]
        if k==1:
            assert vals==[1,1]
        if k%2==0:
            assert vals[0]==vals[1]
            assert (val<1 if k<=src["order"] else val>1)
        steps.append(dict(k=k,relative_gap=pretty(val-1,val-1,27)))
    saving=target[0]-sigma[1],target[1]-sigma[0]
    return dict(U=pretty(*target,26),sigma=pretty(*sigma,26),U_minus_sigma=pretty(*saving,26),
                burst=steps,max_escape=pretty(max(-T[i][i] for i in range(6)),
                                             max(-T[i][i] for i in range(6)),8),
                min_time=pretty(min(v),min(v),14),R0=R0)


F=Q
wanted=R0
orders=range(2,15,2)
target=[F(1),F(1),wanted]+[r**(k//2) for k in orders]


def inspect(pi,T,M):
    n=len(pi)
    assert sum(pi)==1 and min(pi)>0
    ee=[F(0),F(0)]
    for i in range(n):
        assert sum(T[i])+sum(M[i])==0 and T[i][i]<0 and M[i][i]==0
        assert sum(pi[j]*(T[j][i]+M[j][i]) for j in range(n))==0
        for j in range(i):
            assert min(T[i][j],T[j][i],M[i][j],M[j][i])>=0
            a,b=pi[i]*(T[i][j]+M[i][j]),pi[j]*(T[j][i]+M[j][i])
            if a==b:
                continue
            if a<b:
                a,b=b,a
            assert b>0
            for k,z in enumerate(logbox(a/b)):
                ee[k]+=(a-b)*z
    raw=[[lam*(i==j)-T[i][j]-beta*M[i][j] for j in range(n)] for i in range(n)]
    y=solve(raw,[F(1)]*n)
    assert min(y)>0
    R=sum(a*b for a,b in zip(pi,y))
    # Left propagation, in contrast to the original right recursion.
    p=pi[:]
    vals=[]
    for k in range(1,25):
        p=[sum(p[i]*M[i][j] for i in range(n)) for j in range(n)]
        vals.append(sum(p))
    return [F(1),vals[0],R]+vals[1:14:2], ee, vals, y


def original(doc):
    src=doc['selected']
    pi=list(map(F,src['pi']))
    T,M=[[list(map(F,row)) for row in src[key]] for key in ['T','M']]
    for i in range(6):
        for j in range(6):
            assert (T[i][j]==0 if i//3!=j//3 else M[i][j]==0)
    vec,cost,vals,y=inspect(pi,T,M)
    assert vec[:3]==target[:3]
    for k,v in enumerate(vals,1):
        delta=v/r**(k//2)-1
        l,h=map(F,doc['audit']['burst'][k-1]['relative_gap'])
        assert l<=delta<=h
        assert delta==0 if k==1 else (delta<0 if k%2==0 and k<=14 else delta>0)
    U=[d*x for x in logbox(F(20,3))]
    diff=U[0]-cost[1], U[1]-cost[0]
    assert F(doc['audit']['U_minus_sigma'][0])<=diff[0]<=diff[1]<=F(doc['audit']['U_minus_sigma'][1])
    assert diff[0]>F("3e-12")
    return vec,cost,vals,U


def scaled(mu,d):
    T,M=[[[F(0)]*4 for _ in range(4)] for _ in range(2)]
    for i in range(4):
        x=1+d*(2*(i%2)-1)
        M[i][3-i]=mu*x
        T[i][i^1]=mu*(2-x)
        T[i][i]=-2*mu
    a,c,v,_=inspect([F(1,4)]*4,T,M)
    assert v[1::2]==[(mu**2*(1-d*d))**j for j in range(1,13)]
    return a,c,v


def route(L,j):
    n=j+1
    back=L**-4
    T,M=[[[F(0)]*n for _ in range(n)] for _ in range(2)]
    for i in range(n):
        for k,t in [((i+1)%n,L),((i-1)%n,back)]:
            (M if (k-i)%2 else T)[i][k]=t
        T[i][i]=-L-back
    a,c,v,_=inspect([F(1,n)]*n,T,M)
    assert a[1]==j*(L+back)/(j+1)
    assert a[2]>0 and v[j-1]>=L**j/n
    return a,c,v


def mix(doc,L):
    a,c,v,U=original(doc)
    mu=F("0.95")
    terms=[(a,c,v)]+[scaled(mu,e) for e in [F(".6"),F(".9")]]+[route(L,j) for j in orders]
    assert terms[1][0][2]>wanted>terms[2][0][2]
    matrix=list(zip(*(row for row,_,_ in terms)))
    w=solve(matrix,target)
    assert min(w)>0 and sum(w)==1
    def dot(a):
        return sum(y*v for y,v in zip(w,a,strict=True))
    burst=[dot(x) for x in zip(*(q for _,_,q in terms))]
    assert burst[0]==1 and burst[1:14:2]==target[3:] and burst[15]>r**8
    cost=[dot(t) for t in zip(*(c for _,c,_ in terms))]
    if L==1000:
        assert cost[0]>U[1]
    else:
        assert cost[1]<U[0]
    # Compact exact encoding of the weights using a single integer denominator.
    from math import lcm
    D=lcm(*(y.denominator for y in w))
    N=[int(y*D) for y in w]
    assert [F(t,D) for t in N]==w
    return dict(speed=str(L),reverse=str(L**-4),mu=str(mu),states=14+sum(j+1 for j in orders),
                labels=["reference witness","slow d=0.6","slow d=0.9"]+["cycle "+str(j) for j in orders],
                weights=[show(t,13) for t in w], common_denominator_hex=hex(D),
                numerators_hex=[hex(t) for t in N], mean_rate=str(burst[0]),
                weighted_integral=str(dot(matrix[2])),
                even=[str(burst[j-1]/r**(j//2)) for j in orders],
                rel_gap_16=show(burst[15]/r**8-1),rel_gap_3=show(burst[2]/r-1),
                U=bracket(*U),witness_cost=bracket(*c),sigma=bracket(*cost),
                saving=bracket(U[0]-cost[1],U[1]-cost[0],28),
                added_cost=bracket(cost[0]-c[1],cost[1]-c[0],28))


def response(pi,T,M):
    # Only the anchor state 0 of a component will be linked to the other blocks.
    n=len(pi)
    assert sum(pi)==1 and min(pi)>0
    for j in range(n):
        assert sum(T[j])+sum(M[j])==0 and sum(pi[i]*(T[i][j]+M[i][j]) for i in range(n))==0
    A=[[lam*(i==j)-T[i][j]-beta*M[i][j] for j in range(n)] for i in range(n)]
    y=solve(A,[F(1)]*n)
    col=solve(A,[F(i==0) for i in range(n)])
    assert min(y)>0 and min(col)>0
    x=sum(v*w for v,w in zip(pi,col))/pi[0]
    R=sum(v*w for v,w in zip(pi,y))
    # If an extra positive outflow times potential difference divided by
    # anchor mass is smaller than margin, all resulting potentials stay positive.
    return pi[0], x, y[0], col[0], R, min(t/u for t,u in zip(y,col))


def blocks(data,speed):
    doc=data["selected"]
    vec=list(map(F,doc["pi"]))
    T,M=[[list(map(F,row)) for row in doc[key]] for key in ('T','M')]
    out=[response(vec,T,M)]
    for d in (F(".6"), F(".9")):
        mu=F(".95")
        T,M=[[[F(0)]*4 for _ in range(4)] for _ in range(2)]
        for i in range(4):
            u=1+d*(2*(i%2)-1)
            T[i][i]=-2*mu
            T[i][i^1]=mu*(2-u)
            M[i][3-i]=mu*u
        out.append(response([F(1,4)]*4,T,M))
    for n in range(3,16,2):
        T,M=[[[F(0)]*n for _ in range(n)] for _ in range(2)]
        for i in range(n):
            j=(i+1)%n
            B=M if i<n-1 else T
            B[i][j]=speed
            B[j][i]=speed**-4
            T[i][i]=-speed-speed**-4
        out.append(response([F(1,n)]*n,T,M))
    return out


def link(data,row):
    w=[F(int(x,16),int(row['common_denominator_hex'],16)) for x in row['numerators_hex']]
    assert min(w)>0 and sum(w)==1
    info=blocks(data,F(row['speed']))
    assert len(w)==len(info)==10
    pi,x,y,d,R,margin=zip(*info)
    assert sum(a*b for a,b in zip(w,R))==wanted
    p=[a*b for a,b in zip(w,pi)]
    assert x[1]<x[0] and y[1]>y[0]
    assert all(x[i]<x[0] and y[i]<y[0] for i in range(2,10))
    # Use effective conductances a_i = f_i/(1+f_i d_i/p_i).
    eps=F(1,10000)
    a=[eps*t for t in p]
    a[0]=p[0]/d[0]
    j=[(x[i]-x[1])*a[i] for i in range(10)]
    assert sum(j)>0
    center=sum(t*u for t,u in zip(j,y))/sum(j)
    a[1]=-sum(a[i]*(center-y[i]) for i in range(10) if i!=1)/(center-y[1])
    assert min(a)>0
    flux=[]
    corrections=[a[i]*(center-y[i]) for i in range(10)]
    assert sum(corrections)==0 and sum(t*u for t,u in zip(x,corrections))==0
    for i in range(10):
        assert -corrections[i]<p[i]*margin[i]
        val=y[i]+d[i]*corrections[i]/p[i]
        if i==0:
            assert val==center
            continue
        assert p[i]>a[i]*d[i]
        flow=a[i]*p[i]/(p[i]-a[i]*d[i])
        assert flow>0 and flow*(center-val)==corrections[i]
        flux.append(flow)
    return dict(states=77,speed=row["speed"],effective_factor=str(eps),edges=len(flux),
                anchor_mass=[show(v,12) for v in p],balanced_flux=[show(v,12) for v in flux],
                anchor_potential=show(center,25),R=str(wanted),saving=row["saving"],
                checks=["mass","stationary","positive_resolvent","zero_R_change","equal_flow_pairs"])


def main():
    steps=['.00005','.0001','.0002','.0004','.0006','.0008','.001','.0012','.0015','.002','.003']
    weights=['.001','.002','.004','.007','.01','.02','.03','.04','.05','.08','.1']
    trials=[]
    for step in steps:
        for tau in weights:
            u=create(-Q(step),Q(tau),14)
            trials.append(dict(x=str(-Q(step)),tau=tau,saving=audit(u)["U_minus_sigma"]))
    best=max(trials,key=lambda v:Q(v["saving"][0]))
    u=create(Q(best['x']),Q(best['tau']),14)
    doc=json.loads(json.dumps(dict(g=g,d=d,lambda_=lam,beta=beta,den=den,trials=trials,
                                   selected=u,audit=audit(u)),default=str))
    print(best,doc["audit"]["burst"][13:16],flush=True)
    doc['failed_cost']=mix(doc,F(1000))
    out=[]
    for j in [4,5,6,8]:
        row=mix(doc,F(10**j))
        ans=link(doc,row)
        print(row['states'],row['speed'],row['saving'],row['rel_gap_16'],row['rel_gap_3'],flush=True)
        out.append(dict(mixture=row,connection=ans))
    doc['exact']=out
    path=HERE/'fourteen.json'
    text=json.dumps(doc,indent=2)+"\n"
    if sys.argv[1:]==['--write']:
        path.write_text(text,encoding='utf8',newline='\n')
    assert path.read_text(encoding='utf8')==text


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    main()
