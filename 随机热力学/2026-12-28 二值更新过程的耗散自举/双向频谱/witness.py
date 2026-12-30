"""Certify the leading coefficient for a fixed two-sided realization.

Uses rational vectors and componentwise integer residuals. Decimal inverse
iteration only proposes vectors. No numerical linear algebra package needed.
"""
from pathlib import Path
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
import json
import sys

ROOT=Path(__file__).resolve().parent
P=60
B=10**P
T=10**32
ERR=Q(1,10**34)
K,L=Q(512,729),Q(256,81)


def propose(x,d,shifts):
    # Inverse iteration in the physical (mass) inner product.
    with localcontext() as ctx:
        ctx.prec=84
        X=[D(-1)]+[D(t)/B for t in x]+[D(1)]
        w=[D(t)/B for t in d]
        c=[D(3)/(2*(r-l)) for l,r in zip(X,X[1:])]
        for j,shift in enumerate(shifts):
            a=D(shift)
            diag=[u+v-a*t for u,v,t in zip(c,c[1:],w)]
            beta=[]
            for i in range(1,len(d)):
                g=c[i]/diag[i-1]
                beta.append(g)
                diag[i]-=c[i]*g
            v=[D(1)]+[D(0)]*(len(d)-1)
            # A nonzero first component of each eigenvector is guaranteed,
            # but very small overlaps may require a denser starting vector.
            if j or len(d)>50:
                v=[D(1+(i*337+j*223)%179)/180 for i in range(len(d))]
            for iteration in range(7):
                y=[t*u for t,u in zip(w,v)]
                for i,g in enumerate(beta):
                    y[i+1]+=g*y[i]
                y[-1]/=diag[-1]
                for i in range(len(d)-2,-1,-1):
                    y[i]=(y[i]+c[i+1]*y[i+1])/diag[i]
                m=max(map(abs,y))
                v=[t/m for t in y]
            z=[D(0)]+v+[D(0)]
            value=sum(q*(r-l)**2 for q,l,r in zip(c,z,z[1:]))/sum(t*u*u for t,u in zip(w,v))
            yield int(value*B),[int(t*B) for t in v]


def scaled(q):
    v=Q(q)*B
    assert v.denominator==1
    return v.numerator


def digits(t,n):
    return ("-" if t<0 else "")+str(abs(t)//10**n)+"."+str(abs(t)%10**n).zfill(n)


def span(lo,hi,n=25):
    assert lo<=hi
    return [digits(lo*10**n//1,n),digits(-((-hi*10**n)//1),n)]


def analyze(parameters):
    x,d=([scaled(t) for t in parameters[k]] for k in ("locations","mass"))
    n=len(x)
    assert 2<=n<=1000 and n==len(d)==len(parameters["shifts"])
    assert min(d)*10**5>B and sum(d)<10**5*B
    marks=[-B]+x+[B]
    gaps=[v-u for u,v in zip(marks,marks[1:])]
    assert min(gaps)>0
    u=[B*B-v*v for v in x]
    z=[v*t for v,t in zip(d,u)]
    norm=sum(q*w for q,w in zip(z,u))
    normy=sum(q*w*v*v for q,w,v in zip(z,u,x))
    assert norm<B**5 and normy<B**7
    # Direct rational Green integral and mixed product.
    green=0
    lhs=0
    for v,t in zip(x,z):
        green+=t*(B-v)*(2*lhs+t*(B+v))
        lhs+=t*(B+v)
    penalty=Q(green,3*B**8)
    moments=[Q(norm,B**5),Q(normy,B**7),Q(sum(q*w*v for q,w,v in zip(z,u,x)),B**6),penalty]
    prev=B
    signs=""
    loss=0
    rows=[]
    exact=[0]*4
    max_component=0
    for lam,vec in propose(x,d,parameters["shifts"]):
        assert len(vec)==n and max(map(abs,vec))==B
        assert (lam-prev)*1000>B
        prev=lam
        v0=[0]+vec+[0]
        for i,h in enumerate(d):
            l,r=gaps[i:i+2]
            y,v,w=v0[i:i+3]
            num=3*B**3*(r*(v-y)+l*(v-w))-2*l*r*lam*h*v
            den=2*l*r*B**2*h
            # |(H v)_i/d_i - lambda v_i| <= 10^-46
            assert abs(num)*10**46<=den,(i,lam,"residual")
            max_component=max(max_component,-((-abs(num)*B)//den))
        N=sum(t*v*v for t,v in zip(d,vec))
        A=sum(t*v for t,v in zip(z,vec))
        C=sum(t*v*j for t,v,j in zip(z,vec,x))
        p=Q(A*A,N*B**5)
        q=Q(C*C,N*B**7)
        mix=Q(A*C,N*B**6)
        for k,m in enumerate([p,q,mix,p*B/lam]):
            exact[k]+=m*T//1
        loss+=abs(mix)*T//1
        assert abs(mix)>ERR
        signs+=("b" if mix>0 else "c")
        rows.append([span(Q(lam,B)-ERR,Q(lam,B)+ERR,25),
                     span(mix-ERR,mix+ERR,32)])
    # Dimension exhausts the spectrum. Check Parseval and Green separately.
    for known,calc in zip(moments,exact):
        assert Q(calc,T)-n*ERR<=known<=Q(calc+n,T)+n*ERR
    assert len(rows)==n
    lo=K*(Q(loss,T)-n*ERR)
    hi=K*(Q(loss+n,T)+n*ERR)
    value=(lo-L*penalty,hi-L*penalty)
    assert 0<value[0]<value[1]<Q("0.05376449194")
    return dict(interior=n,phases=n+2,full_states=n+3,grid=P,
                largest_residual_at_most=digits(max_component,P),modes=signs,
                moments=[span(t,t) for t in moments],linear=span(lo,hi),
                penalty=span(L*penalty,L*penalty),gain=span(*value),entries=rows)


def run():
    data=json.loads((ROOT/"inputs.json").read_bytes())
    result={}
    previous=Q(0)
    for sample in data:
        row=analyze(sample)
        n=row["interior"]
        print(n,row["gain"],row["largest_residual_at_most"],flush=True)
        assert Q(row["gain"][0])>previous
        previous=Q(row["gain"][1])
        if n==30:
            old=json.loads((ROOT.parent/"临界六阶"/"large.json").read_bytes())["leading"]
            assert Q(old["gain"][0])>=Q(row["gain"][0]) and Q(old["gain"][1])<=Q(row["gain"][1])
            for (ev,mix),root,product in zip(row["entries"],old["spectrum"],old["signed_products"]):
                for t,y in [(ev,root),(mix,product)]:
                    assert max(Q(t[0]),Q(y[0]))<=min(Q(t[1]),Q(y[1]))
        result[str(n)]=row
    return result


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("No flags or --write.")
    data=run()
    path=ROOT/"witness.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(data,indent=1)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(path.read_bytes())
