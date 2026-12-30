"""Exact path identities for the long-window certificate, with no eigensolver."""
from fractions import Fraction as F
import sys
from pathlib import Path
import json
from slow import d, x as switch, tilt, r as slow_r
from verify import col, prod, mv, trans, pretty

here=Path(__file__).resolve().parent
s=F(4,5)
zero=F(0)


def dotrow(v,M):
    return mv(trans(M),v)


def power(t,x,M):
    for _ in range(t):
        x=mv(M,x)
    return x


def build(comps,isolates):
    edges=[]
    chi=[]
    for n,m in comps:
        i=len(chi)
        chi+=[1]*n+[-1]*m
        edges.extend((i+a,i+n+b) for a in range(n) for b in range(m))
    N=len(chi)
    pi=[F(3+j) for j in range(N+isolates)]
    pi=[w/sum(pi) for w in pi]
    W=[[zero]*N for _ in range(N)]
    t=[[zero]*N for _ in range(N)]
    c=[F(51+j,54) for j in range(len(pi))]
    for i,j in edges:
        W[i][j]=W[j][i]=F(2*i+j+2)
        t[i][j]=F(3*(2*i+9),j+7)
        t[j][i]=1/t[i][j]
    flow=[[s*g*h/(c[i]*c[j]) for j,(g,h) in enumerate(zip(a,b))]
          for i,(a,b) in enumerate(zip(W,t))]
    total=sum(map(sum,flow))
    M=[[y/(pi[i]*total) for y in a] for i,a in enumerate(flow)]
    assert prod(pi[:N],mv(M,col(N)))==1
    W0=sum(map(sum,W))/total
    P=[[v/sum(a) for v in a] for a in W]
    m=[sum(a)/(total*W0) for a in W]
    assert sum(m)==1 and dotrow(m,P)==m
    for i,j in edges:
        assert pi[i]*pi[j]*M[i][j]*M[j][i]*c[i]**2*c[j]**2==s**2*(W[i][j]/total)**2
        assert pi[i]*M[i][j]==pi[j]*M[j][i]*t[i][j]**2
        assert chi[i]==-chi[j] and m[i]*P[i][j]==m[j]*P[j][i]
    return edges,M,P,m,pi,c,W0,t,chi


def check(k,comps,isolates):
    edges,M,P,m,pi,c,W0,t,chi=build(comps,isolates)
    n=len(m)
    a=[W0*m[i]/(pi[i]*c[i]**2) for i in range(n)]  # exponential of mass log
    p=F(1,k-1)
    v=[F((5*i+2)%11-5,60) for i in range(n)]
    z=[F((7*i+5)%13-6,50) for i in range(n)]
    H=col(n,0)
    hz=col(n,0)
    sumf=col(n,0)
    ebb=col(n,0)
    ez=[[zero]*n for _ in range(n)]
    ezfull=[[zero]*n for _ in range(n)]
    mass=burst=zz=b2=eh=zero
    adj=[[j for j,y in enumerate(row) if y] for row in P]
    def walk(path,prob,factor):
        i=path[-1]
        if len(path)==k+1:
            yield path,prob,factor
        else:
            for j in adj[i]:
                val=factor*t[i][j]*(a[i] if len(path)>1 else 1)
                yield from walk(path+[j],prob*P[i][j],val)
    count=0
    for i in range(n):
        for path,prob,term in walk([i],m[i],F(1)):
            j=path[-1]
            inner=path[1:-1]
            B=(v[i]+v[j])/2-p*sum(v[u] for u in inner)
            Z=(z[i]-z[j])/2
            h=-B+Z
            assert 1+h>0
            mass+=prob
            eh+=prob*h
            burst+=prob*term/(c[i]*c[j])
            zz+=prob*Z**2
            b2+=prob*B**2
            for q in inner:
                H[q]+=prob*p*h/m[q]
                hz[q]+=prob*p*Z/m[q]
                sumf[q]+=prob*p*(1+h)
                ebb[q]-=prob*p*B
            for q in (i,j):
                sumf[q]-=prob*(1+h)/2
                ebb[q]+=prob*B/2
            for q,w in zip(path,path[1:]):
                ez[q][w]+=prob*Z
                ezfull[q][w]+=prob*(1+h)
            count+=1
    assert mass==1 and eh==0
    assert W0*burst==prod(pi[:n],power(k,col(n),M))/s**k
    assert all(1+u>0 for u in H) and prod(m,H)==0
    assert hz==col(n,0) and ebb==sumf
    powers=[[power(j,f,P) for j in range(k+1)] for f in [v,z]]
    vp,zp=powers
    for i in range(n):
        S=sum(row[i] for row in vp[1:k])
        V=sum(vp[abs(a1-a2)][i] for a1 in range(1,k) for a2 in range(1,k))
        assert H[i]==-p*(S-p*V)
    sz=list(map(sum,zip(*zp[:k])))
    for i,j in edges:
        assert ezfull[i][j]-ezfull[j][i]==ez[i][j]-ez[j][i]
        assert ez[i][j]-ez[j][i]==m[i]*P[i][j]*(sz[i]-sz[j])
    assert zz==sum(m[i]*z[i]*(z[i]-zp[k][i])for i in range(n))/2
    assert b2==sum(m[i]*v[i]*((v[i]+vp[k][i])/2-2*p*sum(b[i] for b in vp[1:k])+
                    p*p*sum(vp[abs(a1-a2)][i] for a1 in range(1,k) for a2 in range(1,k)))
                    for i in range(n))
    assert sum(m[i]*P[i][j]*(sz[i]-sz[j])**2 for i,j in edges)==sum(
               m[i]*(z[i]-zp[k][i])*sz[i]for i in range(n))
    # Track the mass of all visible isolates before inserting the tangent.
    left=sum(t0*t1*t1 for t0,t1 in zip(pi,c))/W0-F(1,k)/W0
    right=(1-F(1,k))*sum(m[i]/a[i]*(1+p*(1-1/c[i]**2)) for i in range(n))
    diff=sum(pi[i]*(c[i]**2-F(1,k))for i in range(n,len(pi)))/W0
    assert left-right==diff and (diff>0 if isolates else diff==0)
    return dict(k=k,components=comps,isolates=isolates,paths=count,b=pretty(W0*burst,W0*burst,9),
                isolate_term=pretty(diff,diff,13),edge_coefficients=len(edges),state_coefficients=n)


def modes():
    tested=0
    for k in [2,4,16,32,64,256,1024]:
        p=F(1,k-1)
        for xi in [F(-1),F(0),F(1),-1+switch/k,1-switch/k,F(1,4),F(-2,3)]:
            a=(1-xi)/2
            powers=[F(1)]
            for _ in range(k):
                powers.append(xi*powers[-1])
            h=sum(powers[:-1])/k
            assert 0<=h<=1 and k*(1-xi)*h==1-xi**k
            S=sum(powers[1:-1])
            V=p*p*(k-1+2*sum((k-1-j)*powers[j]for j in range(1,k-1)))
            B=(1+powers[k])/2-2*p*S+V
            assert 0<=B<=4 and abs(a*S)<=1 and abs(a*V)<=2*p
            assert abs(a*(p*S-V))<=3*p
            tested+=1
    return tested


def networks():
    # Read the saved eight-state matrices. Compare exact endpoint labels
    # and both signs separately against the matrix propagation.
    rows=json.loads((here/"slow.json").read_bytes())["rows"]
    counts=[]
    for row in rows:
        args=row["selected"]
        L,rho,tau=[F(args[i])for i in ("L","rho","tau")]
        A=1+L*rho/2
        B=1+tilt*L*rho
        k=row["k"]
        pi=list(map(F,args["pi"]))
        M=[list(map(F,line)) for line in args["M"]]
        v=col(8)
        for j in range(1,k+3):
            v=mv(M,v)
            if j%2:
                continue
            prob=(1-(1-switch/k)**j)/2
            for start,sig in [(2,-1),(6,1)]:
                assert 2*sum(pi[start:start+2])==tau
                total=zero
                for i,a1 in enumerate((1,-1)):
                    factor=zero
                    for a2 in (1,-1):
                        factor+=(prob if a1!=a2 else 1-prob)*A**(sig*(a1-a2))*B**((a1-a2)//2)
                    assert factor*slow_r**(j//2)==v[start+i]
                    total+=2*pi[start+i]*factor
                assert total==tau*(1-prob+prob*(B+1/B)/(A*A+A**-2))
        counts.append(dict(k=k,labels=4*(k//2+1)))
    return counts


def run():
    trials=[]
    for comps,isolates in [([(1,1)],0),([(1,1),(1,1)],2),([(2,2)],1),([(3,2),(2,1)],2)]:
        for k in [2,4,6]:
            trials.append(check(k,comps,isolates))
    return dict(exact_path_tests=trials,total_paths=sum(x["paths"] for x in trials),
                spectrum=modes(),label_tests=networks())


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    out=run()
    content=json.dumps(out,indent=2)+"\n"
    path=here/"long_audit.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content
    print(out["total_paths"],"paths",out["spectrum"],"spectral tests",out["label_tests"])
