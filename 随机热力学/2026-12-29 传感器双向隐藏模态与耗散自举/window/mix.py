"""Exact repair of all lower even moments. Standalone verifier of witness.json."""
from fractions import Fraction as F
from decimal import Decimal, localcontext
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("run without -O")
beta=F(4698,15625)
lam=F(-7,20)
d=F(3,5)
g=F(12,5)
r=1-d*d
wanted=F(561589062500,213372287401)
orders=range(2,23,2)
target=[F(1),F(1),wanted]+[r**(k//2) for k in orders]


def solve(mat, rhs):
    # Independent forward elimination and back substitution.
    n=len(rhs)
    rows=[list(map(F,v))+[F(w)] for v,w in zip(mat,rhs,strict=True)]
    assert all(len(u)==n+1 for u in rows)
    for i in range(n):
        j=next(j for j in range(i,n) if rows[j][i])
        rows[i],rows[j]=rows[j],rows[i]
        for u in rows[i+1:]:
            if u[i]:
                m=u[i]/rows[i][i]
                for j in range(i,n+1):
                    u[j]-=m*rows[i][j]
    y=[F(0)]*n
    for i in reversed(range(n)):
        y[i]=(rows[i][-1]-sum(a*b for a,b in zip(rows[i][:-1],y)))/rows[i][i]
    assert [sum(a*b for a,b in zip(v,y)) for v in mat]==rhs
    return y


def logbox(x):
    # Decimal.ln is correctly rounded (ROUND_HALF_EVEN).
    with localcontext() as ctx:
        ctx.prec=76
        v=Decimal(x.numerator)/Decimal(x.denominator)
        return [F(v.next_minus().ln().next_minus()), F(v.next_plus().ln().next_plus())]


def show(x, places=25):
    with localcontext() as ctx:
        ctx.prec=places
        return format(Decimal(x.numerator)/Decimal(x.denominator),"E")


def bracket(lo,hi,places=24):
    assert lo<=hi
    u=10**places
    def fmt(x):
        sign="-" if x<0 else ""
        return sign+str(abs(x)//u)+"."+str(abs(x)%u).zfill(places)
    return [fmt((lo*u)//1),fmt(-((-hi*u)//1))]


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
    return [F(1),vals[0],R]+vals[1:22:2], ee, vals, y


def original():
    doc=json.loads((ROOT/'witness.json').read_bytes())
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
        assert delta==0 if k==1 else (delta<0 if k%2==0 and k<=22 else delta>0)
    U=[d*x for x in logbox(F(20,3))]
    diff=U[0]-cost[1], U[1]-cost[0]
    assert F(doc['audit']['U_minus_sigma'][0])<=diff[0]<=diff[1]<=F(doc['audit']['U_minus_sigma'][1])
    assert diff[0]>F("5.3157e-14")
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


def mix(L):
    a,c,v,U=original()
    mu=F("0.95")
    terms=[(a,c,v)]+[scaled(mu,e) for e in [F(".6"),F(".9")]]+[route(L,j) for j in orders]
    assert terms[1][0][2]>wanted>terms[2][0][2]
    matrix=list(zip(*(row for row,_,_ in terms)))
    w=solve(matrix,target)
    assert min(w)>0 and sum(w)==1
    def dot(a):
        return sum(y*v for y,v in zip(w,a,strict=True))
    burst=[dot(x) for x in zip(*(q for _,_,q in terms))]
    assert burst[0]==1 and burst[1:22:2]==target[3:] and burst[23]>r**12
    cost=[dot(t) for t in zip(*(c for _,c,_ in terms))]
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
                rel_gap_24=show(burst[23]/r**12-1),rel_gap_3=show(burst[2]/r-1),
                U=bracket(*U),witness_cost=bracket(*c),sigma=bracket(*cost),
                saving=bracket(U[0]-cost[1],U[1]-cost[0],28),
                added_cost=bracket(cost[0]-c[1],cost[1]-c[0],28))


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    obj=[mix(F(10**k)) for k in [6,8]]
    for row in obj:
        print(row['states'],row['speed'],row['saving'],row['weights'][:5],row['rel_gap_24'])
    data=json.dumps(obj,indent=2)+"\n"
    dest=ROOT/"mix.json"
    if sys.argv[1:]:
        dest.write_text(data,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==data
