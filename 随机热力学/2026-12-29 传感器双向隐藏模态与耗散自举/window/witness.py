"""Six-state witnesses for the fixed-weight finite-order tests. Rational arithmetic."""
from fractions import Fraction as Q
from math import isqrt
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from verify import inv, prod, trans, col, mv, cost_pairs, log_bounds, pretty

if not __debug__:
    raise RuntimeError("do not use -O")

g = Q('2.4')
d = Q('.6')
s = Q('.8')
a,b = 1-d,1+d
r = s*s
h = 1+g
W = g*g-d*d
q = Q('.65')
n = Q('.05568')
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
    scale = 1+Q(".01692")*x
    change = Q(".8362")*x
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


def main():
    candidates=[]
    for x in ["-0.001","-0.0003","-0.00026","-0.00021","-0.0001"]:
        for tau in ["0.001","0.005","0.01","0.02"]:
            sc=create(Q(x),Q(tau),22)
            row=audit(sc)
            candidates.append(dict(x=x,tau=tau,U_minus_sigma=row['U_minus_sigma']))
    selected=max(candidates,key=lambda u:Q(u['U_minus_sigma'][0]))
    src=create(Q(selected['x']),Q(selected['tau']),22)
    info=audit(src)
    assert Q(info["U_minus_sigma"][0])>Q("5e-14")
    assert min(Q(x['U_minus_sigma'][0]) for x in candidates)<0
    data=dict(g=g,d=d,lambda_=lam,beta=beta,den=den,runs=candidates,selected=src,audit=info)
    dest=HERE/'witness.json'
    text=json.dumps(data,default=str,indent=2)+"\n"
    if sys.argv[1:]==["--write"]:
        dest.write_text(text,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==text
    print(len(candidates),"tested, best",selected,"next order",info["burst"][-1])


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    main()
