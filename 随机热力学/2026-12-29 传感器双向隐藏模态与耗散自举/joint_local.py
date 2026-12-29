"""Local contact and parameter interpolation checks using integer interval arithmetic."""
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
import csv
import json
import sys
from curvature import I
from verify import log_bounds,pretty


def box(a,b):
    return I.make(min(a.lo,b.lo),max(a.hi,b.hi))


def ln(v):
    return I(log_bounds(Q(v.lo,v.unit))[0],log_bounds(Q(v.hi,v.unit))[1])


def imp(f):
    if isinstance(f,I):
        return Q(f.lo,f.unit)
    return Q(f)


def mat():
    return [[I(0) for _ in range(4)] for _ in range(4)]


def local(row,diagnostic=False,early=False):
    G,L,N,width,delta=row
    g=I(Q(G,1000));L=I(Q(L,10**4));N=I(Q(N,10**4))
    h=1+g
    r=I(Q(16,25));d=I(Q(3,5));s=I(Q(4,5))
    W=g*g-d*d
    P=h/W;E=g*P-1;J=P+E
    tau=I(Q(delta**2,8000000))
    mu=tau;nu=tau*Q(11,10);eps=tau*Q(5,4);gamma=tau*Q(6,25)
    x=ln((1+d)/(1-d))/2
    y=ln((g+d)/(g-d))/2
    R=1+r*((x+y)/d-P)
    w=I(Q(width,10**6))
    iv=I(-1,1)
    a=1-d;b=1+d
    # The full contact box. The first derivative is bounded from the derivative at contact.
    H=[];A=[];B=[];X=[]
    sign=[-1,1,-1,1]
    for i in range(4):
        e=sign[i]
        point=1+e*d; t0=g-e*d
        t=t0+iv*w
        X.append(point+iv*w)
        # Interior H'', B'', A'' from the rational forms. Exterior H''=A''=0.
        H2=box(I(0),J*W/t**3)
        B2=box(-1/t0**2,h/t**3)
        A2=box(I(0),(h-t)/t**3)
        H1=e*J*d/t0
        B1=e*P*d/t0
        A1=E/t0
        # Although the three second derivatives jump at the endpoints, their
        # combination has a shared value for the contact weight z=s, c=d.
        H.append((R+(H1+H2*iv*w/2)*iv*w,H1+H2*iv*w,H2))
        A.append((e*(P*d-y)+(A1+A2*iv*w/2)*iv*w,A1+A2*iv*w,A2))
        B.append((R/r-d*d/r+(B1+B2*iv*w/2)*iv*w,B1+B2*iv*w,B2))
    m=mat()
    C=[];C1=[];B1=[];A1=[]
    for i in range(4):
        other=i^1
        if i%2==0:
            C.append(H[i][0]+H[other][0]+L*(X[i]*X[other]+r)-N*r*(X[i]+X[other])-4*gamma-2*nu*I(0,1)*w*w)
        C1.append(H[i][1]+L*X[other]-N*r-2*nu*iv*w)
        B1.append((B[i][1]+L+2*mu*iv*w-N*X[i^2])/4)
        A1.append(sign[i]*(A[i][1]-L+N*X[i^2])/4)
    P0=(sum(v[0] for v in B)+L*sum(X)-N*(X[0]*X[2]+X[1]*X[3]+2*r)
        +4*mu*I(0,1)*w*w)/4+eps*d*d/r
    Q0=(sum(e*(a[0]-L*u) for e,a,u in zip(sign,A,X))
        -N*(X[0]*X[2]-X[1]*X[3]))/4-eps*(x+d/r)
    H0=(C[0]*C[1]).sqrt()/(2*s)
    Hs=(H0+2*gamma/s)/(1-eps)
    p=P0/(1-eps)
    assert min(imp(v) for v in [C[0],C[1],Hs-p,Q0])>0
    M=Hs/2+((Hs/2-1)**2+Hs-p).sqrt()
    t=(M*M-1).sqrt();z=1/M;c=t/M
    # Hessian of the reduced inequality after minimizing over the bias.
    # Multiply by c*(1-eps)>0. The log term is linear after this elimination.
    H1=[H0*C1[i]/(2*C[i//2]) for i in range(4)]
    Z=[(M*H1[i]-B1[i])/t for i in range(4)]
    if early:
        Z=[(H1[i]-M*B1[i])/t for i in range(4)]
    for i in range(4):
        ci=C[i//2]
        for j in range(4):
            cj=C[j//2]
            if i==j:
                # Bound z*H0*H''/(2Ci)-(B''+e*c*A'')/4 without interval cancellation.
                e=sign[i];T0=g-e*d;T=T0+iv*w
                val=(2*z*H0*J*W/ci-h-e*c*(h-T))/(4*T**3)
                entry=box(val,1/(4*T0**2))-nu*z*H0/ci-mu/2
            elif (i^j)==1:
                entry=z*H0*L/(2*ci)
            elif (i^j)==2:
                entry=N*(1-sign[i]*c)/4
            else:
                entry=I(0)
            m[i][j]=entry+(-1 if i//2==j//2 else 1)*z*H0*C1[i]*C1[j]/(4*ci*cj) \
                - Z[i]*Z[j]/((M**2 if early else M)*(2*M-Hs)*(1-eps))
    # Transform endpoints into the common and opposite variations.
    assert imp(2*M-Hs)>0 and imp(t)>0
    B=[[I(0)]*4 for i in range(4)]
    for i in range(4):
        for j in range(4):
            p=i%2;q=j%2
            u=1-i//2*2;v=1-j//2*2
            B[i][j]=(m[p][q]+u*m[p+2][q]+v*m[p][q+2]+u*v*m[p+2][q+2])/2
    if diagnostic:return B
    pivots=[]
    for i in range(4):
        pivots.append(imp(B[i][i]))
        if pivots[-1]<=0:
            return pivots
        for j in range(i+1,4):
            for k in range(i+1,4):
                B[j][k]=B[j][k]-B[i][j]*B[i][k]/B[i][i]
    return pivots


def contrast(row):
    G,l,n,_,_=row
    mm=local([G,l,n,0,0],True)
    g=I(Q(G,1000));L=I(Q(l,10000));N=I(Q(n,10000))
    d=I(Q(3,5));s=I(Q(4,5))
    W=g*g-d*d
    P=(g+1)/W;E=g*P-1;J=P+E
    X=ln((1+d)*(g+d)/((1-d)*(g-d)))/(2*d)
    R=1+s*s*(X-P)
    A=(2-R)/(s*s*d*d)
    D=R+(L-N)*s*s
    S=J*d/s+E*s/d
    C=2*A+2*(N-L)/(d*d)
    a,b=1-d,1+d
    f,t=g-d,g+d
    v=[J*d+(L*a-N*s*s)*f,J*d-(L*b-N*s*s)*t]
    y=[S+(-L*a+N*s*s)*f/(s*d),S+(-L*b+N*s*s)*t/(s*d)]
    k=[f,-t]
    worst=Q(0)
    for i,j in product(range(4),repeat=2):
        p=1-i%2;q=1-j%2
        raw=4*mm[i][j]*k[p]*k[q]
        if i//2!=j//2:exact=I(0)
        else:
            M=1 if i==j else -L*W
            correction=N*[a,b][p]*k[p]**2 if i==j else I(0)
            if i<2:exact=M+correction-y[p]*y[q]/C
            else:exact=M-correction-v[p]*v[q]/(2*D)
        diff=raw-exact
        assert diff.lo<=0<=diff.hi
        worst=max(worst,imp(diff.hi)/diff.unit,-imp(diff.lo)/diff.unit)
    assert worst<Q(1,10**16)
    return pretty(worst,worst,20)[1]


def interpolation(grid):
    # Coefficients for rate interpolation and monotonicity on the omitted tail.
    assert grid[0][0]>=2600 and 2852<=grid[-1][0]<=2875
    for u,v in zip(grid,grid[1:]):
        assert 0<v[0]-u[0]<=min(u[4],v[4])
        g=Q(v[0],1000);d=Q(3,5)
        J=(2*g+1+d*d)/(g*g-d*d)
        assert J*d/(g+d)>max(u[1],v[1])*Q(31,40000)-min(u[2],v[2])*Q(16,250000)
    d=Q(3,5); s=Q(4,5); r=s*s
    tails=[]
    for G,l,n,_,delta in grid:
        g=Q(G,1000);L=Q(l,10000);N=Q(n,10000)
        W=g*g-d*d
        J=(2*g+1+d*d)/W
        slack=J*d/(g+d)-L*Q(31,4)+N*r
        assert slack>=0 and 0<L<=Q(27,1000) and 0<N<=Q(49,1000) and 0<delta<=50
        tails.append(pretty(slack,slack,9)[0])
    # B'(x) >=20.4/(g+d)^2 - Pd/(g+d).  The worst A' costs E/(g+d).
    assert Q("20.4")/Q("3.5")**2-(Q(".563")*d+Q(".463"))/Q("3.2")>2*Q(".049")*Q("7.75")
    # For |H_gg| and slope bounds use g>=2.6; expand in 1/(g+-d).
    # Derivatives of J,E,P and the contact slope coefficients.
    g=Q("2.6")
    J=lambda k: ((1+d)**2/(g-d)**(k+1)-(1-d)**2/(g+d)**(k+1))/(2*d)
    E=lambda k: ((1+d)/(g-d)**(k+1)+(1-d)/(g+d)**(k+1))/2
    P=lambda k: J(k)-E(k)
    # Each returns (-1)^k/k! times the k-th derivative.
    assert 0<J(0)<Q("1.03") and 0<E(0)<Q(".463") and 0<P(0)<Q(".563")
    def prod2(f,g):
        return 2*sum(f(j)*g(2-j) for j in range(3))
    slope=prod2(lambda k:d*J(k),lambda k:(g-d)**(-k-1))
    asym=prod2(E,lambda k:(g-d)**(-k-1))
    assert slope<Q(".47") and asym<Q(".34")
    Bgg=2*P(2)-2*g/(g*g-d*d)**2
    assert 0<Bgg<Q(".19")
    # Max positive remainder of the three g-derivatives on a single coordinate.
    # z>=0, A and B enter with a minus sign.
    # H_xx=(2g+1+d^2)/t^3, with t=h-x in [g-d,g+d].
    Hxxgg=12*(2*g+1+d*d)/2**5-12/Q(2)**4
    assert Hxxgg==Q("1.71")
    # h+e*c*x >= h-x for 0<=c<=1, a<=x<=b, hence B+ecA is convex.
    assert (g+1)-(1+d)>=2 and 1-d>=0
    assert 2*(1-Q("1.03")*d*d/4)-2*Q(".049")*r*Q("7.75")>1
    # -B_xx - e c A_xx: inside = -(h+ec(x))/(h-x)^3.
    # outside = +1/(g+-d)^2 with second derivative <= 6/2^4.
    assert 6/Q(2)**4<=Q(".38")
    # On the circular arc |z-s|<=2|c-d|.
    hquad=Hxxgg/2+Q(".47")/2
    assert hquad<=Q("1.1")
    slope2=Q(".47")*2/s+Q(".34")
    assert slope2**2/(4*Q(".8"))+Q(".19")*Q(5,2)<Q(5,4)
    assert Q(".47")**2/(4*Q(".235"))<Q(".24")
    assert Q(".8")+Q(".38")/2<1
    return tails


def coverage(grid):
    path=Path(__file__).with_name("joint_coverage.csv")
    rows=[list(map(int,line)) for line in list(csv.reader(path.read_text().splitlines()))[1:]]
    assert len(rows)==2*len(grid)
    data=[]
    for bits,limit in [(54,40),(53,80)]:
        saved=[r[1:] for r in rows if r[0]==bits]
        assert [r[:5] for r in saved]==grid
        for r in saved:
            nodes,exterior,near,tests,worst,depth=r[5:]
            assert nodes==2*(exterior+near)-45 and min(nodes,near,exterior)>0
            assert 16*exterior<=tests<=16*(nodes-near)
            assert worst>limit and 0<depth<=130
        data.append(dict(bits=bits,total=[sum(r[j] for r in saved) for j in range(5,9)],
                         min_units=min(r[9] for r in saved),max_depth=max(r[10] for r in saved)))
    return data


def observations(grid):
    from visible_check import build
    from verify import verify,inv,mv,col,prod,opposite
    from moment_audit import solve
    out=[]
    for G,*_ in grid:
        g=Q(G,1000);h=g+1;d=Q(3,5);s2=1-d*d
        c0=2*h-s2
        for rho in [Q(0),Q(1,2),Q(9,10)]:
            (T,M,p),_=build(rho,Q(1,1000),g)
            check=verify(T,M,p,d,g)
            assert Q(check["sigma"][0])>Q(check["U"][1])
            A=[opposite(U,v,v) for U,v in zip(T,p)]
            def coord(t):
                return [2*h-c0*w for w in solve([[-e for e in row] for row in t])]
            x=list(map(coord,T));y=list(map(coord,A))
            for i in range(2):
                mean=lambda v:prod(p[i],v)
                assert mean(x[i])==mean(y[i])==1
                assert mean([u*v for u,v in zip(x[i],y[i])])==s2
                assert mean([u*v for u,v in zip(y[i],mv(M[i],x[1-i]))])==s2
                # Recompute the two raw observables via the stationary silent matrices.
                fut=mv(inv(T[i]),col(4,-1))
                R=mean(fut)
                R2=mean(mv(inv(T[i]),[-t for t in fut]))
                W=mean(mv(inv(T[i]),mv(M[i],mv(inv(T[1-i]),col(4)))))
                assert R==(2*h-1)/c0 and c0**2*R2==s2+4*h**2-4*h
                assert c0**2*W==s2+4*h**2-4*h*s2
            out.append(dict(g=str(g),rho=str(rho),cost=check["sigma"],upper=check["U"]))
    return out


def main():
    path=Path(__file__)
    grid=[list(map(int,r)) for r in list(csv.reader(path.with_name("joint_grid.csv").read_text().splitlines()))[1:]]
    assert len(grid)==10
    places=14
    def down(v):return [pretty(p,p,places)[0] for p in v]
    contact=[]
    for r,old in zip(grid,[100,150,300,500,800,1000,1000,1000,1000,1000]):
        p=local(r)
        assert len(p)==4 and min(p)>0
        trial=r[:3]+[old,r[4]]
        contact.append(dict(g_milli=r[0],original_radius=old,earlier_pivots=down(local(trial)),
            superseded_formula_pivots=down(local(trial,early=True)),
            radius=r[3],pivots=down(p),difference_upper=contrast(r)))
    data=dict(contact=contact,tail_slack=interpolation(grid),coverage=coverage(grid),
              observations=observations(grid))
    print(len(grid),"contact boxes, 160 matrix entries and",len(data["observations"]),"full-law chains.")
    print(data["coverage"])
    dest=path.with_suffix(".json")
    if sys.argv[1:]:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(dest.read_bytes())


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use without -O. Optional --write.")
    main()
