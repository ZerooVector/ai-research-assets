"""Connect every block by reversible hidden flux. No irreducibility assumption needed."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
from mix import solve,lam,beta,wanted,show

HERE=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("run without -O")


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


def blocks(speed):
    doc=json.loads((HERE/'witness.json').read_bytes())['selected']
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
    for n in range(3,24,2):
        T,M=[[[F(0)]*n for _ in range(n)] for _ in range(2)]
        for i in range(n):
            j=(i+1)%n
            B=M if i<n-1 else T
            B[i][j]=speed
            B[j][i]=speed**-4
            T[i][i]=-speed-speed**-4
        out.append(response([F(1,n)]*n,T,M))
    return out


def link(row):
    w=[F(int(x,16),int(row['common_denominator_hex'],16)) for x in row['numerators_hex']]
    assert min(w)>0 and sum(w)==1
    info=blocks(F(row['speed']))
    assert len(w)==len(info)==14
    pi,x,y,d,R,margin=zip(*info)
    assert sum(a*b for a,b in zip(w,R))==wanted
    p=[a*b for a,b in zip(w,pi)]
    assert x[1]<x[0] and y[1]>y[0]
    assert all(x[i]<x[0] and y[i]<y[0] for i in range(2,14))
    # Use effective conductances a_i = f_i/(1+f_i d_i/p_i).
    eps=F(1,10000)
    a=[eps*t for t in p]
    a[0]=p[0]/d[0]
    j=[(x[i]-x[1])*a[i] for i in range(14)]
    assert sum(j)>0
    center=sum(t*u for t,u in zip(j,y))/sum(j)
    a[1]=-sum(a[i]*(center-y[i]) for i in range(14) if i!=1)/(center-y[1])
    assert min(a)>0
    flux=[]
    corrections=[a[i]*(center-y[i]) for i in range(14)]
    assert sum(corrections)==0 and sum(t*u for t,u in zip(x,corrections))==0
    for i in range(14):
        assert -corrections[i]<p[i]*margin[i]
        val=y[i]+d[i]*corrections[i]/p[i]
        if i==0:
            assert val==center
            continue
        assert p[i]>a[i]*d[i]
        flow=a[i]*p[i]/(p[i]-a[i]*d[i])
        assert flow>0 and flow*(center-val)==corrections[i]
        flux.append(flow)
    return dict(states=157,speed=row["speed"],effective_factor=str(eps),edges=len(flux),
                anchor_mass=[show(v,12) for v in p],balanced_flux=[show(v,12) for v in flux],
                anchor_potential=show(center,25),R=str(wanted),saving=row["saving"],
                checks=["mass","stationary","positive_resolvent","zero_R_change","equal_flow_pairs"])


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    rows=json.loads((HERE/"mix.json").read_bytes())
    ans=[link(row) for row in rows]
    for row in ans:
        print(row['speed'],row['edges'],row['balanced_flux'][:3],row['saving'])
    dest=HERE/"connected.json"
    raw=json.dumps(ans,indent=2)+"\n"
    if sys.argv[1:]:
        dest.write_text(raw,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==raw
