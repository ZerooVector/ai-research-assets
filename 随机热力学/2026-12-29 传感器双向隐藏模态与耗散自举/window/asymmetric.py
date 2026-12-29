"""Unequal stationary masses at the two ends of a new visible pair.

All rates, the invariant measure and the tilted integral are rational.
No reference to a numerical optimizer is needed to check the costs.
"""
from fractions import Fraction as F
import sys
from pathlib import Path
import json

if not __debug__:
    raise RuntimeError("do not disable assertions")
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
from verify import cost_pairs, log_bounds, pretty, inv, mv, col, prod
from thresholds import data, I, z, view

g, d = F("2.4"), F(".6")
s, r = F(".8"), F(".64")
f, t, h = g-d, g+d, 1+g
W = f*t
a, b = 1-d, 1+d


def build(q, n, rho, tau, tilt):
    beta = n*W
    lam = q-1
    B = (2*h+lam)/(1-beta)
    K = 2*h-r+beta*r+lam*B
    assert B>b and K>0
    u = tilt*rho
    # Rational parametrization of alpha^2 + sqrt(1-alpha^2)^2 = 1.
    alpha = -2*u/(1+u*u)
    scale = (1-u*u)/(1+u*u)
    assert scale>0 and scale**2+alpha**2==1
    p = tau*(1-alpha)
    v = tau*(1+alpha)
    # Both old pairs have constant rate product. Keep the low rate a on the
    # positive side fixed and determine the high rate by unit mean.
    # A quadratic in the first old flow can have irrational roots. Instead
    # solve for its opposite mass, keeping the forward rate exactly a.
    rate = 1-tau*scale*a
    rev = 1-tau*scale*b
    p0 = F(1,2)-p
    p2 = 1-p-p0
    l0 = a
    l2 = (rate-p0*l0)/p2
    # rev=q0*r/l0 + (1-v-q0)*r/l2
    q0 = (rev-(1-v)*r/l2)/(r/l0-r/l2)
    q2 = 1-v-q0
    pi = [[p0,p,p2],[q2,v,q0]]
    assert min(pi[0]+pi[1])>0
    plus = [l0,tau*scale*a/p,l2]
    minus = [r/l2,tau*scale*b/v,r/l0]
    assert all(j*k==r for j,k in zip(plus,minus[::-1]))
    assert prod(pi[0],plus)==prod(pi[1],minus)==1
    flows = [[w*y for w,y in zip(ps,rates)] for ps,rates in zip(pi,[plus,minus])]
    def coords(ps,inflow,mid):
        det = ps[0]*inflow[2]-ps[2]*inflow[0]
        R1,R2=1-ps[1]*mid,r-inflow[1]*mid
        vals = [(R1*inflow[2]-R2*ps[2])/det,mid,(R2*ps[0]-R1*inflow[0])/det]
        assert prod(ps,vals)==1 and prod(inflow,vals)==r
        return vals
    # On side +, middle coordinate is the image of b-f*rho.
    # On side -, it is above b. Only actual ordering matters.
    X = [coords(pi[0],flows[1][::-1],h-W/(f*(1+rho))),
         coords(pi[1],flows[0][::-1],b+f*rho)]
    assert X[0][0]<X[0][1]<X[0][2] and X[1][0]<X[1][2]<X[1][1]
    assert max(X[0]+X[1])<B
    T,M = [[[F(0)]*6 for _ in range(6)] for _ in range(2)]
    for j, fu in enumerate((plus, minus)):
        shift=3*j
        for i,rate in enumerate(fu):
            M[shift+i][5-shift-i]=rate
        ids = sorted(range(3),key=lambda i:X[j][i])
        prev=net=0
        for i,l in zip(ids,ids[1:]):
            net += flows[1-j][2-i]-flows[j][i]
            dx = X[j][l]-X[j][i]
            dh = 2*h-r+beta*r+lam*X[j][i]+fu[i]*(X[j][i]-2*h-lam-beta*X[1-j][2-i])
            F1 = (prev+pi[j][i]*dh)/dx
            F2 = F1-net
            assert min(F1,F2)>0
            T[shift+i][shift+l] = F1/pi[j][i]
            T[shift+l][shift+i] = F2/pi[j][l]
            prev=F2*dx
    tot = [x/2 for ps in pi for x in ps]
    for i in range(6):
        T[i][i]=-sum(T[i])-sum(M[i])
    return dict(q=q,n=n,lam=lam,beta=beta,K=K,B=B,rho=rho,tau=tau,tilt=tilt,
                T=T,M=M,pi=tot,X=X[0]+X[1],alpha=alpha)


def check(src):
    T,M,pi,X = [src[k] for k in ("T","M","pi","X")]
    lam, beta, B, K = [src[k] for k in ("lam","beta","B","K")]
    assert sum(pi)==1 and min(pi)>0
    one = col(6)
    assert prod(pi,mv(M,one))==1
    Q = [[t+m for t,m in zip(y,w)] for y,w in zip(T,M)]
    pairs = []
    for i in range(6):
        assert sum(Q[i])==sum(pi[j]*Q[j][i] for j in range(6))==0
        for j in range(6):
            assert sum(M[i][l]*M[l][j] for l in range(6))==r*(i==j)
            assert M[i][j]>=0 and (i//3!=j//3 or M[i][j]==0)
            assert i//3==j//3 or T[i][j]==0
            if i>j:
                assert min(Q[i][j],Q[j][i])>=0 and bool(Q[i][j])==bool(Q[j][i])
                pairs.append((pi[i]*Q[i][j],pi[j]*Q[j][i]))
    seen = {0}
    for _ in range(5):
        seen |= {j for i in seen for j in range(6) if Q[i][j]>0}
    assert len(seen)==6
    A = [[lam*(i==j)-T[i][j]-beta*M[i][j] for j in range(6)] for i in range(6)]
    y = mv(inv(A),one)
    assert min(y)>0 and prod(pi,y)==(B-1)/K and [B-K*v for v in y]==X
    cost = [2*x for x in cost_pairs(pairs)]
    ref = [d*x for x in log_bounds(b*t/(a*f))]
    diff = ref[0]-cost[1],ref[1]-cost[0]
    slope = [-x/(src["tau"]*src["rho"]**2) for x in diff[::-1]]
    return dict(R=prod(pi,y),sigma=pretty(*cost,28),saving=pretty(*diff,28),
                scaled=pretty(*slope,12),max_exit=pretty(max(-Q[i][i] for i in range(6)),
                                                          max(-Q[i][i] for i in range(6)),6))


def run(q,n,tilt):
    c = data(q=F(q),n=F(n),g=g)
    q,n,tilt = map(F,[q,n,tilt])
    Rm = c.q-c.n*c.k-z*c.T**2/c.D
    Rp = c.q+c.n*c.k-c.Y**2/(2-c.D)
    expected = Rm+c.D*(2*I(tilt)-c.T*I(d)/c.D)**2
    rows=[]
    best=None
    for x in ["0.01","0.003","0.001","0.0003","0.0001","0.00003","0.00001"]:
        rho=F(x)
        tau=rho**2
        src=build(q,n,rho,tau,tilt)
        ans=check(src)
        rows.append(dict(rho=x,tau=tau,**ans))
        if best is None or F(ans["saving"][0])>best[0]:
            best=F(ans["saving"][0]),src
    if (q,n)==(F(".65"), F(".05568")):
        assert all(F(v["saving"][1])<0 for v in rows)
    else:
        assert best[0]>F("9e-15") and Rm.hi<0 and Rp.lo>0
    assert F(rows[-1]["scaled"][0])>F(view(expected,16)[0])-F("0.00002")
    assert F(rows[-1]["scaled"][1])<F(view(expected,16)[1])+F("0.00002")
    return dict(q=q,n=n,tilt=tilt,Rm=view(Rm,16),Rp=view(Rp,16),
                limit=view(expected,16),rows=rows,selected=best[1])


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    results = []
    for params in [(".65",".05568",".178"),(".64",".0565",".1765"),
                   (".64",".057",".1765"),(".62",".0555",".174")]:
        record=run(*params)
        results.append(record)
        print(params,record["limit"],record["rows"][-1]["scaled"],check(record["selected"])["saving"])
    dest=here/"asymmetric.json"
    output=json.dumps(results,default=str,indent=2)+"\n"
    if sys.argv[1:]:
        dest.write_text(output,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==output
