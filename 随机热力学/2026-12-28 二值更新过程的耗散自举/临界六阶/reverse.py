"""Read ray.json, recover fluxes from the right, and check the full generator."""
from decimal import Decimal, localcontext
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent


def dec(t):
    return Decimal(t.numerator)/Decimal(t.denominator)


def check(values,t):
    assert Q(values[0])<=t<=Q(values[1]),(values,t)


def audited(a,h,z,mu,alpha,result):
    n=len(z)
    assert n==result["phases"]
    delta=[m*(1-a*x) for m,x in zip(mu,z)]
    assert z==sorted(set(z)) and min(mu+alpha+delta)>0
    assert sum(alpha)==sum(mu)==sum(delta)==1
    assert sum(m*x for m,x in zip(mu,z))==0
    assert sum(m*x for m,x in zip(alpha,z))==a
    P,N=[None]*(n-1),[None]*(n-1)
    acc=net=Q(0)
    for i in range(n-1,0,-1):
        x=z[i]
        acc+=mu[i]*(h*x+a*(1+x*x))
        dx=x-z[i-1]
        N[i-1]=acc/dx
        net+=delta[i]-alpha[i]
        P[i-1]=N[i-1]+net
        acc=P[i-1]*dx
    assert min(P+N)>0
    H=sha256()
    for block in [z,mu,alpha,delta,P,N]:
        for v in block:
            H.update(("%s/%s\n"%(v.numerator,v.denominator)).encode())
    assert H.hexdigest()==result["sha256"]
    # A has mean dwell one here. Every other choice only changes the entry rate.
    rows={-1:{i:alpha[i] for i in range(n)}}
    probs={-1:Q(1,2)}
    for i,x in enumerate(z):
        probs[i]=mu[i]/2
        row=rows[i]={-1:delta[i]/mu[i]}
        if i:row[i-1]=N[i-1]/mu[i]
        if i+1<n:row[i+1]=P[i]/mu[i]
        assert min(row.values())>0
    for i,row in rows.items():
        row[i]=-sum(row.values())
        if i>=0:
            assert sum(v for j,v in row.items() if j>=0)==-1+a*z[i]
            assert sum(v*z[j] for j,v in row.items() if j>=0)==-a-(1+h)*z[i]
    residual={k:Q(0) for k in rows}
    cost=Decimal(0)
    for i,row in rows.items():
        for j,rate in row.items():
            v=probs[i]*rate
            residual[j]+=v
            if i<j:
                w=probs[j]*rows[j][i]
                cost+=2*dec(v-w)*dec(v/w).ln()
    assert sum(probs.values())==1 and not any(residual.values())
    peak=max(-rows[i][i] for i in range(n))
    check(result["peak"],peak)
    check(result["trial"],Q(cost))
    base=dec(2*a)*dec((1+a)/(1-a)).ln()+dec(a)*dec((h+2*a)/(h-2*a)).ln()
    check(result["F2"],Q(base))
    check(result["F2_minus_trial"],Q(base-cost))
    check(result["over_a6"],Q(base-cost)/a**6)
    return n+1


def recover(knots,coeff,tr):
    z=list(knots[1:-1])
    a,h=Q(tr["a"]),Q(tr["h"])
    m=[a*x for x in coeff]
    y=[Q(j%2==0)-sum(p*x**j for p,x in zip(m,z)) for j in range(4)]
    cm=y[1]/y[0]
    var=y[2]/y[0]-cm*cm
    skew=y[3]/y[0]-cm**3-3*var*cm
    # A two-point law with mean cm. The centered sum is skew/var.
    total=skew/var
    disc=total**2+4*var
    q=10**68
    rough=int(dec(disc).sqrt()*q)
    assert Q(rough,q)**2<=disc<Q(rough+1,q)**2
    l=cm+(total-Q(rough,q))/2
    r=cm+(total+Q(rough,q))/2
    wl=y[0]*(r-cm)/(r-l)
    mu=[wl]+m+[y[0]-wl]
    f=[mass*(1+a*x+(1+h**-2)*a*a*(x*x-1)) for mass,x in zip(m,z)]
    r0=1-sum(f)
    right=(a-sum(p*x for p,x in zip(f,z))-l*r0)/(r-l)
    return a,h,[l]+z+[r],mu,[r0-right]+f+[right]


def main():
    doc=json.loads((here/"ray.json").read_bytes())
    jobs=[]
    for item in doc["networks"]:
        tau=Q(item["tau"])
        n=item["intervals"]
        s=min(Q(1),-(8+3*tau)/16)
        z=[-1+(1+s)*Q(i,n) for i in range(n+1)]
        if s!=1:z.append(Q(1))
        # Difference of slopes of the cubic obstacle, evaluated explicitly.
        c=[(v-u)*(3*tau+8*(u+x+v))/( -48*(1-x*x))
           for u,x,v in zip(z,z[1:],z[2:])]
        assert min(c)>0
        jobs.extend((z,c,tr) for tr in item["trials"])
    pair=doc["m4"]
    jobs.extend((list(map(Q,pair["knots"])),list(map(Q,pair["weights"])),tr) for tr in pair["tests"])
    states=0
    for z,c,tr in jobs:
        m=recover(z,c,tr)
        states+=audited(*m,tr)
    assert len(jobs)==78
    print(len(jobs),"networks,",states,"states, full stationary generators and record laws verified")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise ValueError("no options")
    with localcontext() as ctx:
        ctx.prec=115
        main()
