"""Exact generators under two moment constraints. They fail the full record test."""
import sys
import json
from pathlib import Path
from fractions import Fraction as F
from verify import inv,mv,prod,log_bounds,edge_cost,pretty

def base(d,g,L,U,m,c,tau0):
    z=1-d*d
    ell0=(z-2*m+m*m*(1-c*c))/(2*d)
    den=ell0**2-m*m*c*c
    ell=ell0-den*tau0/(2*d)
    tau=den*tau0/(ell**2-m*m*c*c)
    assert 0<tau<1
    p=(1-tau*m)/(1-tau)
    q=(d+tau*ell)/(1-tau)
    t=[p-q,m*(1-c),m*(1+c),p+q]
    pi=[(1-tau)/2,tau/2,tau/2,(1-tau)/2]
    return tau,pi,t

def six(d,g,L,U,m,c,tau0):
    tau,_,t=base(d,g,L,U,m,c,tau0)
    z=1-d*d
    # Equal conditional masses on matching pairs make Z equal under both signs.
    u=(1-tau)/2
    F1=tau*t[1];R1=tau*t[2]
    F0=u*t[0]
    F2=1-F1-F0
    R0=(u*(z-tau*t[1]*t[2])-F2*(1-R1))/(F0-F2)
    R2=1-R1-R0
    p=[u,tau,u]
    a1=[F0/u,t[1],F2/u];a2=[R2/u,t[2],R0/u]
    return p,a1,a2

def make(d,g,L,U,m,c,tau0,n):
    z=1-d*d;h=1+g;c0=2*h-z
    if n==6:
        p,t1,t2=six(d,g,L,U,m,c,tau0)
        y1,y2=[L],[U]
    else:
        tau,p,t1=base(d,g,L,U,m,c,tau0)
        t2=t1
        y1,y2=[L,U],[L,U]
    dim=n//2
    assert sum(p)==1 and min(p)>0 and p==p[::-1]
    C=[]
    for t,r,y in ((t1,t2[::-1],y1),(t2,t1[::-1],y2)):
        if min(t) <= 0:
            raise ValueError('visible rate')
        assert prod(p,t)==prod(p,r)==1
        pr=[a*b for a,b in zip(p,r)]
        assert prod(pr,t)==z
        x0=1-prod(p[1:-1],y);x1=z-prod(pr[1:-1],y)
        lo=(x1-r[-1]*x0)/(r[0]-r[-1])
        Y=[lo/p[0],*y,(x0-lo)/p[-1]]
        assert prod(p,Y)==1 and prod(pr,Y)==z
        T=[[F(0)]*dim for i in range(dim)]
        pref=last=F(0)
        for i in range(dim-1):
            delta=Y[i+1]-Y[i]
            if delta <= 0:
                raise ValueError('coordinate order')
            pref+=p[i]*(r[i]-t[i])
            drift=p[i]*(c0+(Y[i]-2*h)*t[i])
            P=(last+drift)/delta
            N=P-pref
            if min(P,N) <= 0:
                raise ValueError('hidden flux')
            T[i][i+1]=P/p[i];T[i+1][i]=N/p[i+1]
            last=N*delta
        for i in range(dim):
            T[i][i]=-sum(T[i])-t[i]
        assert [prod(p,row) for row in zip(*T)]==[-v for v in pr]
        residual=mv(inv(T),[F(-1)]*dim)
        assert [2*h-c0*u for u in residual]==Y
        assert prod(p,residual)==(2*h-1)/c0
        C.append(T)
    pi=[a/2 for a in p+p]
    Q=[[F(0)]*n for i in range(n)]
    for i in range(n):
        start=i//dim*dim
        Q[i][start:start+dim]=C[i//dim][i%dim]
        Q[i][n-1-i]=(t1+t2)[i]
        assert sum(Q[i])==0
    assert not any(prod(pi,col) for col in zip(*Q))
    costs=list(map(sum,zip(*(edge_cost(pi[i]*Q[i][j],pi[j]*Q[j][i])
                                for i in range(n) for j in range(i+1,n)))))
    U0=[d*x for x in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    q4=prod(p,[(a*b)**2 for a,b in zip(t1,t2[::-1])])-z*z
    assert q4>0
    return pi,Q,(U0[0]-costs[1],U0[1]-costs[0]),q4


cases=[
 ('2.4',95315345,119307778,77740699,21608691),
 ('2.7',68585303,140084204,88902615,48130411),
 ('2.9',53790744,150565783,94990951,55436177),
 ('3',46546914,155554546,97704462,58034776),
 ('3.05',42938903,158011299,98987697,59157232),
 ('3.085',40415926,159719201,99858509,59884359),
 ('3.09',40055353,159962643,99981204,59984677)]

def examine():
    data = []
    for gs,*raw in cases:
        pars = [F(k,10**8) for k in raw]
        d,g = F(3,5),F(gs)
        for n in (6,8):
            verified = []
            witnesses = []
            for exponent in range(1,14):
                row = dict(tau0_exponent=exponent)
                verified.append(row)
                try:
                    pi,Q,v,q4 = make(d,g,*pars,F(1,10**exponent),n)
                except ValueError as exc:
                    row["rejected"] = str(exc)
                    continue
                row["saving"] = pretty(*v,27)
                row["four_flips_excess"] = pretty(q4,q4,27)
                row["max_exit"] = pretty(*([max(-Q[i][i] for i in range(n))]*2),8)
                if v[0] > 0:
                    witnesses.append((v[0],exponent,pi,Q))
            assert witnesses
            _,step,pi,Q = max(witnesses)
            data.append(dict(d=str(d),g=gs,states=n,inputs=list(map(str,pars)),
                             grid=verified,best_tau0_exponent=step,pi=list(map(str,pi)),
                             Q=[list(map(str,r)) for r in Q]))
    return data


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use without -O. Optional --write.")
    data = examine()
    path = Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert json.loads(path.read_bytes()) == data
    print(len(data),"strict witnesses,",sum(len(v["grid"]) for v in data),"trial steps checked.")
