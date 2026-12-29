"""Independent checks of the weak-contrast identities, including raw edge fluxes.

The exact Taylor test uses Fraction. Decimal checks compare formulas and
illustrate scales. They are separate from the continuum proof in WeakSignal.cs.
"""
import csv
import json
import sys
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

if not __debug__:
    raise RuntimeError("do not use -O")
ROOT=Path(__file__).resolve().parent
getcontext().prec=90
DEN=10**48
one=D(1)
two=D(2)


def atanh(x):
    return ((1+x)/(1-x)).ln()/2


def asinh(x):
    return (x+(1+x*x).sqrt()).ln()


def sinh(x):
    return (x.exp()-(-x).exp())/2


def cosh(x):
    return (x.exp()+(-x).exp())/2


def log3(x):
    return one/3 if not x else (atanh(x.sqrt())/x.sqrt()-1)/x


def show(x):
    return format(x,".24f")


def check_series():
    # Test the first four nonconstant coefficients of the implicit root
    # in the unscaled original secular equation, in Q[z]/(z^6).
    n=6
    def add(*terms):
        return [sum(x) for x in zip(*terms,strict=True)]
    def scale(x,b):
        return [b*t for t in x]
    def rev(x):
        r=[1/x[0]]
        while len(r)<n:
            k=len(r)
            r.append(-sum(r[j]*x[k-j] for j in range(k))/x[0])
        return r
    def mul(*terms):
        v=unit
        for t in terms:
            v=[sum(v[j]*t[k-j] for j in range(k+1)) for k in range(n)]
        return v
    unit=[Q(1)]+[Q(0)]*(n-1)
    z=[Q(0),Q(1)]+[Q(0)]*(n-2)
    g=[Q(2),Q(51,40),-Q(801,896),Q(367497,256000),-Q(5739902109,2207744000),Q(0)]
    W=add(mul(g,g),scale(z,-1))
    ig=rev(g)
    x=[Q(1,2*i+1) for i in range(n)]
    for i in range(n):
        x=add(x,scale(mul(*([z]*i+[ig]*(2*i+1))),Q(1,2*i+1)))
    m=mul(add(unit,scale(z,-1)),add(x,scale(mul(g,rev(W)),-1)))
    v=add(mul(m,m),scale(mul(z,add(g,unit),add(g,z),rev(W),rev(W)),4),scale(unit,-1))
    assert v==[0]*n
    return dict(coefficients=list(map(str,g[:-1])),psi=list(map(str,v)))


def secular(d,g):
    z=d*d
    W=g*g-z
    m=(1-z)*((atanh(d)+atanh(d/g))/d-g/W)
    return m*m+4*z*(1+g)*(g+z)/(W*W)-1


def contact(d):
    lo,hi=2*DEN,3*DEN
    assert secular(d,D(2))>0>secular(d,D(3))
    while hi-lo>1:
        k=(hi+lo)//2
        if secular(d,D(k)/DEN)>0:
            lo=k
        else:
            hi=k
    return D(hi+lo)/(2*DEN)


def trial(d,gs,shift,counts,worst):
    def zero(key,*values):
        for x in values:
            assert abs(x)<D("1e-33"),(d,shift,key,x)
            worst[key]=max(worst.get(key,0),abs(x))
            counts[key]=counts.get(key,0)+1
    z=d*d
    r=1-z
    s=r.sqrt()
    h0=1/(1+s)
    W0=gs*gs-z
    aa=(1+gs)/W0
    bb=(gs+z)/W0
    u0=2*bb/(1+(1-4*z*aa*bb).sqrt())
    # Solve the original contact linear system.
    a11=1-z*u0*aa
    a12=-(gs*gs+z+2*gs*z)-z*u0*r
    a21=aa+u0*r/W0
    a22=r*(1+u0)
    det=a11*a22-a12*a21
    q=(z*u0*bb*a22-a12*bb)/det
    beta=W0*(a11*bb-z*u0*bb*a21)/det
    gam=1-q
    Q0=(q-beta)/z
    g=gs+shift
    h=1+g
    W=g*g-z
    w=W.sqrt()
    n=beta/W
    P=(g+q)/W
    E=g*P-1
    J=h*P-1+n*r
    e=atanh(d/g)
    X0=(atanh(d)+e)/d
    D0=1+r*(X0-P-n)
    A0=P*d-e
    B0=1+X0-P
    H=J/gam
    R=1+g*H
    G=w*R
    K=R*(R-2)
    B=h+H*W
    m=H-P
    p=m-n*B
    Cp=D0+z*J*H/2
    Ap=A0+d*E*H
    Bp=B0+z*(P-H/2)*H
    t0=Ap+m*R*d-K*e
    Bs=(2*h-gam)/(1-beta)
    Ks=2*h-r+beta*r-gam*Bs
    Ss=J-gam*(P+n*h)/(1-beta)
    p1=(gam**2+Q0*(2*(g+q*r+z)-Q0*z*r))/(gam*W)
    assert min(p,K,Ks,Ss,B-Bs,-t0,n,q,gam)>0
    zero("multipliers",p-z*p1,B-Bs-Ks/gam,Ss-Ks/W,Ks-p*gam*W/(1-beta),
         t0+(K+1)*(e-d/g),Q0-2*(1+u0)*(1+gs+r*u0)/(gs*gs+2*gs+z+2*gs*r*u0-z*r*u0*u0))
    c0=2-D0
    c1=(c0-2*n)/z
    M=P+n*(1-g)
    A=E+n*(g-z)
    L=J-r*M
    nt=2*g*n
    k=n*(g*g+z)
    el=(1+g*Q0)/W-n+M
    pz=Q0+nt+(nt*(g*c1-2*el)-z*el*el)/c0
    base=(Q0-2*n*(1+g)-J*J/D0)/g**2
    zero("multipliers",L-A-z*M,z*pz-q-n*(g*g+z+2*g*z)+L**2/c0)
    if not shift:
        zero("critical",pz,base)
    else:
        assert min(base,pz)>0
    alpha=-B0-P
    eta=1+g*P-B0
    offset=2*D0+J*(1-g)-gam
    def raw(x,Z,Av):
        return (alpha+P*x-Z,eta+(x-2*h+gam)*Av+Z,
                ((2*h-r+beta*r-gam*x)*Av-J*x+offset)/2)

    def point(t,typ):
        # v and phi(v), together with literal primitives of theta and theta².
        sign=one if t>=0 else -one
        if typ==0:
            ell=t*d
            wx=(W+ell**2).sqrt()
            u=wx-g
            C=D0+J*u
            Ft=P*ell-asinh(ell/w)
            Bt=B0+P*u
            ul=ell/wx
            Cl=J*ul
            Bl=P*ul
            Al=P-1/wx
            def call(j):
                y=1-u+j*ell
                return raw(y,-((h-y)/w).ln(),1/(h-y))
        else:
            v=abs(t)
            x=d*H*(v if typ==1 else 1)
            if typ==1:
                ell=sign*(d+g*x)
                u=d*x
                C=D0+J*u-gam*x*x/2
                Ft=sign*(A0+E*x)
                Bt=B0+P*u-x*x/2
                ul=sign*d/g
                Cl=sign*(J*d-gam*x)/g
                Bl=sign*(P*d-x)/g
                Al=E/g
            else:
                arg=sign*(e+v)
                ell=G*sinh(arg)
                u=G*cosh(arg)-B+1
                C=Cp
                Ft=sign*t0+K*arg-m*ell
                Bt=Bp-m*(u-z*H)
                ul=ell/(u+B-1)
                Cl=D(0)
                Bl=-m*ul
                Al=K/(u+B-1)-m
            def call(j):
                sig=j*sign
                start=1+sig*d+sig*(g-sig*d)*x
                av=(1+sig*x)/(g-sig*d)
                zz=sig*e+sig*x-x*x/2
                y=1-u+j*ell
                if typ==2:
                    av+=R*R*(1/(B-y)-1/(B-start))
                    zz+=H*(y-start)+K*((B-y)/(B-start)).ln()
                    zero("tail_primitive",av+H-R*R/(B-y))
                zero("involution",h-W*av-(1-u-j*ell))
                return raw(y,zz,av)
        x,y=call(1),call(-1)
        zero("involution",x[0]+Bt-Ft,x[1]+Bt+Ft,y[0]+Bt+Ft,y[1]+Bt-Ft,
             x[2]-C,y[2]-C)
        return dict(ty=typ,l=ell,u=u,C=C,a=Ft,b=Bt,ul=ul,Cl=Cl,Al=Al,Bl=Bl,x=x,y=y)
    pairs=[point(D(j)/4,0) for j in range(-4,5)]
    pairs.extend(point(D(j)/4,1) for j in (-4,-3,-1,1,3,4))
    tails=[point(D(j)/32,2) for j in (-128,-17,-1,0,1,17,128)]
    def edge(i,j,c):
        f=(1+c)/2
        rev=(1-c)/2
        v=1-i["u"]+i["l"]
        vv=1-j["u"]-j["l"]
        p1=1-i["u"]-i["l"]
        p2=1-j["u"]+j["l"]
        qi=i["x"]
        qj=j["y"]
        val=(f-rev)*(f/rev).ln()+4*(f*rev*qi[2]*qj[2]).sqrt()/s
        val+=f*(qi[1]+qj[0]+n*p1*vv+n*r)+rev*(qi[0]+qj[1]+n*p2*v+n*r)
        return val/2
    def terms(i,j):
        S=(i["C"]*j["C"]).sqrt()/s
        mu=((i["b"]+j["b"])-n*((1-i["u"])*(1-j["u"])+i["l"]*j["l"]+r))/2
        ell=(i["a"]+j["a"]+n*(i["l"]*(1-j["u"])+j["l"]*(1-i["u"])))/2
        return S,mu,ell
    def deriv(i,j,c):
        return (i["Cl"]*(j["C"]/i["C"]*(1-c*c)).sqrt()/s-i["Bl"]-c*i["Al"]
                +n*((j["u"]-1+c*j["l"])*i["ul"]+j["l"]-c*(1-j["u"])))
    def star(i,j):
        S,mu,ell=terms(i,j)
        assert S>mu
        rho=s*(S+(S*S+4*(1-mu)).sqrt())/2
        c=(rho*rho-r).sqrt()/rho
        zero("ratio",c*c/(1-c*c)-S/(1-c*c).sqrt()+mu)
        return rho,c
    for i,j in product(pairs+tails,repeat=2):
        S,mu,ell=terms(i,j)
        for c in [D(0),d,-d,D("0.82")]:
            val=edge(i,j,c)
            zero("edge",val-(c*(atanh(c)-ell)+S*(1-c*c).sqrt()-mu))
            if abs(c)==d and i["l"]==c and j["l"]==c:
                zero("contact",val)
            else:
                assert val>0,(d,shift,c,i["l"],j["l"],val)
    V0=log3(z)+log3(z/g**2)/g**3-(Q0+1/g)/W
    ctr=1/(g+w)
    F00=h0*h0-s*h0*V0-ctr*((P+Q0-n)/g-n+h0*(P+n))-n*z*h0*(h0*h0+ctr*ctr)/2
    zero("axis",edge(pairs[4],pairs[4],D(0))*s/(z*z)-F00)
    assert F00>0

    for i in pairs[4:9]+pairs[12:]:
        rho,c=star(i,i)
        u=i["u"]
        V0=L/c0
        t=u/z
        if not i["ty"]:
            V=2*(L+r*n*u)/(2-i["C"]+((2-i["C"])**2+4*u*(L+r*n*u)).sqrt())
            a1=2*n+(-M+2*n*u)*V
            b1=M-2*g*n-2*n*u
            ax=A+u*a1
            bx=A+u*b1
            dv=(r*n+J*V-V**2)/c0
            df=(z*((a1+b1)*(a1-b1)+2*A*(-M*dv+2*n*V+2*n))+ax**2
                +2*g*(2*A+u*a1)*a1-(2*V+u*V**2)*(2*A+u*b1)*b1-A**2*(2*dv+V**2))
            zero("inner",u*dv-V+V0,(g+u)*rho*deriv(i,i,c)-i["l"]*ax+rho*c*bx,
                 (i["l"]*ax)**2-(rho*c*bx)**2-u*(2*z*A*pz+u*df))
        else:
            j1=J-gam*t/2
            f1=(q-z+r*k)/2
            V=2*(L+t*f1)/(2-i["C"]+((2-i["C"])**2+4*u*(L+t*f1)).sqrt())
            de=(f1+z*V*(j1-V))/c0
            y=g*nt
            a1=Q0+V*((1+k)*t-M)
            a=y+z*a1
            b=-nt
            ax=A+t*a
            bx=A+u*b
            f2=((a+y)*a1-z*b*b+
                (y*y*c1-(A+nt)*(el-M)*y-A*A*(Q0-1-k+2*V*(j1-V)))/c0)
            gap=f2+2*A*((1+k)*V-M*de)-(2*A+u*b)*b*(2+u*V)*V-A*A*V*V
            zero("linear",t*de-V+V0,g*rho*deriv(i,i,c)-d*ax+rho*c*bx,
                 (d*ax)**2-(rho*c*bx)**2-z*t*(2*z*A*pz+u*gap))
            assert gap>0
        zero("axis",rho-1-u*V)

    for i,j in product(pairs,repeat=2):
        x,y=i["l"]/d,j["l"]/d
        if x-y<D("1e-30") or x+y<-D("1e-30"):
            continue
        ll=x-y
        ax,ay=i["u"]/z,j["u"]/z
        vx,vy=i["ul"]/d,j["ul"]/d
        dv=(vx-vy)/ll
        du=(ax-ay)/ll
        cr=(ay*vx-ax*vy)/ll
        uv=((ax*vx if not i["ty"] else 0)-(ay*vy if not j["ty"] else 0))/ll
        b0=(Q0-n)/g**2+(P/g-n)*dv-q/g**2*uv+n*cr
        b1=-(i["Bl"]-j["Bl"])/(ll*d)-n*dv-n+z*n*cr
        b2=n*((y*vx-x*vy)/ll-du)-(i["Al"]-j["Al"])/(ll*z)
        rx,ry=i["C"].sqrt(),j["C"].sqrt()
        pen=((i["C"]-j["C"])/(ll*z)*(i["Cl"]/rx+j["Cl"]/ry)/(d*(rx+ry)))
        rho,c=star(i,j)
        v=(rho-1)/z
        mass=(E+z*P)*(ax+ay)/2+(q-z)*((ax**2 if i["ty"] else 0)+(ay**2 if j["ty"] else 0))/4
        mass+=r*n*(z*ax*ay+x*y-1)/2-(rx-ry)**2/(2*z)
        zero("pair",v*(2-rx*ry+z*v)-mass)
        for cc,rr in [(c,rho),(D(0),s)]:
            diff=rr*(deriv(i,j,cc)-deriv(j,i,cc))/(d*ll*z)
            zero("pair",diff-b0+pen-(rr-1)/z*b1-cc*rr/d*b2)
            assert diff>0
        assert b2<D("1e-31")
        if i["ty"]==1 and j["ty"]==0:
            wy=g+j["u"]
            t=(1-y)/ll
            o=1-t
            al=(1+y)/(wy+g)
            vv=(1-z*al*vy)/g
            aa=(g-z*al)/(g*(wy+g))
            bb=aa/g+al*vv
            cc=aa/g-z*al**2/(g*wy)
            fg=t*(t*((E/g-z*n/g)*bb+n*(1/g+1)*aa+(cc+z*n*bb)/g)+o*n*(1+1/g)*vv)
            e1=J/g
            ph=e1/D0
            j1=J-gam*ax/2
            dh=o*j1/g+t*J*al
            d1=t*t*aa*J+gam*o*o/(2*g*g)
            dx=z*o*j1/(g*(rx+D0.sqrt()))
            dy=-z*t*al*J/(ry+D0.sqrt())
            d2=((e1*dx/D0.sqrt()+gam*o/g**2)/rx
                +(e1*dy/D0.sqrt()+J*t*vv)/ry+ph*(dx+dy))/(rx+ry)
            pg=d1*ph+dh*d2
            ni=-(P+n)*vv-n-z*n/g*al-al*((1+z*n*y)/(g*wy)+n)
            no=1/g**2-n-z*n/g*vy-n*(1/g+vy)
            mm=(E+z*P)*(o/g-t*al)/2+(q-z)*ax*o/(4*g)
            mm+=r*n*(z*ay*o/g+o*y-t)/2-z*ll*(dh/(rx+ry))**2/2
            zero("mixed",mm*ll-mass,t*ni+o*no-b1-b2,
                 (fg+pg)*ll-b0-b2+pen+base,pg*ll-e1*ph+pen)
        elif i["ty"]==j["ty"]==1 and y<0:
            lm=2/ll
            zero("opposite",b2,g*g*b0-Q0-(P-n*g-n)*lm,
                 g*g*b1-1+beta+(1+z*n+g*(P+n))*lm)
        elif i["ty"]==j["ty"]==1:
            zero("same",g*g*b0-Q0+2*n,g*g*b1-1+k,g*b2+2*n)
        elif i["ty"]==j["ty"]==0:
            assert b0+b2>(Q0-2*n*(1+g))/g**2 and pen<J*J/(g*g*D0)

    lg=log3(z/g**2)/g**3
    f=(1+g*Q0)/W
    jp=J*H/2
    for i in pairs:
        X=i["l"]/d
        T=i["u"]/z
        V=i["ul"]/d
        j=(i["C"]-D0)/z
        if not i["ty"]:
            ac=T/(g*(g+z*T))
            tac=X*ac-V**3*log3(z*V**2)
            corr=q*T*V/g**2
        else:
            ac=corr=D(0)
            tac=lg if X<0 else -lg
        a=m-n*(1-i["u"])
        b=n*X
        den=a*a-z*b*b
        rt=den.sqrt()
        a1=p1+n*(T-H)
        e1=f-n*g*T
        e2=e1+a/(g+w)+w*b*b/(a+rt)
        dx=w/R*(a1+n*R/(g+w)-b*b/(a+rt))-n
        lt=n*((R*e1-2*a1)/a+H)-f/g
        O=X*lt-tac+K*(b/a)**3*log3(z*(b/a)**2)+(K+1)*lg
        C=i["C"]
        T0=2*(c1-2*h0+2*n*h0-(j+jp)/2+z*(j-jp)**2/(2*(C.sqrt()+Cp.sqrt())**2))/s
        P0=T0-((2*nt+z*e2)*e2-4*n*dx)/(w*rt/R)
        m0=G*rt/K
        theta=atanh(d*b/a)
        weight=(C*Cp).sqrt()/s
        zero("one_tail",O*d**3-K*theta+d*b*B+i["a"]+t0,
             P0*z-4+2*weight+K*(1-m0)**2/m0,
             K/R-a*g-z*b-nt-z*(e1-b))
        for Y in [D("0.5"),D(2),D(3),D(6)]:
            t=d*Y
            y=asinh(t)
            Z=(1+t*t).sqrt()
            c=t/Z
            xi=asinh(t/m0)-y-theta
            # Analytic continuation of the positive tail for testing identities.
            jj=dict(l=G*sinh(xi),u=G*cosh(xi)-B+1,a=t0+K*xi-m*G*sinh(xi),C=Cp,
                    b=Bp-m*(G*cosh(xi)-B+1-z*H))
            root=(G*G*den+K*K*t*t).sqrt()
            diff=(K*K*Y*Y*a*a-R*R*den*(a*a-g*g*b*b))/(a*den*(a*root+R*g*den))
            Z0=(Q0-n)*X/g**2+(P/g-n)*V-corr
            Z0+=i["Cl"]/d*(h0+(jp-j)/(C+(C*Cp).sqrt()))/s+n*(H*V+X*a1/a)
            val=Z0-(i["Bl"]/d+n*B*V)*Y**2/(1+Z)+n*(V*a-b)*diff+Y*(lt-ac+n*K*b*(b-a*V)/(a*den))
            _,_,ell=terms(i,jj)
            dt=(K+2)*(t*Z+y)-K*(t*(m0*m0+t*t).sqrt()+asinh(t/m0))-2*weight*t+O*d**3
            zero("stationarity",val-Z*deriv(i,jj,c)/d**3,
                 G*(a*sinh(y+xi)+d*b*cosh(y+xi))-K*t,
                 dt-2*(y+t*Z-weight*t-ell))
            if xi>=e:
                assert val<0 if Y<=3 else dt>0

    a=p*G
    b=n*G**2
    U1=f+n+z*p1/(g+w)
    V1=p1*w/R-2*n
    U2=nt+z*U1
    V2=2*n*W+z*p1*w/R
    T2=(c1-2*h0+2*n*h0-jp)/s-((2*nt+z*U1)*U1-2*n*V1)/V2
    zero("two_tail",K-a-b-R*U2,a+2*b-R*R*V2,
         z*T2-2+Cp/s+(K-a-b)**2/(a+2*b))
    for i,j in product(tails,repeat=2):
        for c in [D(0),D("0.87")]:
            y=atanh(c)
            l1,l2=asinh(i["l"]/G),asinh(j["l"]/G)
            eps=((1 if l1>0 else -1)+(1 if l2>0 else -1))
            avg=(l1+l2)/2
            val=c*(y-eps*t0/2-K*avg)-Bp-m*R*g+n*(B*B+r)/2
            val+=(Cp/s+a*cosh((l1-l2)/2)*cosh(y+avg)+b*cosh(y+2*avg)/2)/cosh(y)
            zero("two_tail",val-edge(i,j,c))
    return [show(q),show(beta),show((Bs-1)/Ks),show(Ks*Ss)]


def audit():
    series=check_series()
    with (ROOT/"weak.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==16
    for idx,row in enumerate(rows):
        lo,hi,step=map(int,list(row.values())[:3])
        assert (lo,hi,step)==(200*(idx%8),200*(idx%8+1),5-idx//8)
        assert min(map(int,list(row.values())[3:]))>0
        assert 2*int(row["core_boxes"])-int(row["core_attempts"])==200//step
    totals={k:sum(int(row[k]) for row in rows) for k in list(rows[0])[3:]}
    counts={}
    worst={}
    tests=[]
    for num in ("0.000001","0.001","0.01","0.05","0.10","0.20","0.30","0.40"):
        d=D(num)
        gs=contact(d)
        U=2*d*(atanh(d)+atanh(d/gs))
        g4=two+51*d*d/40-801*d**4/896
        rec=dict(d=num,gs=show(gs),U=show(U),root_minus_quartic=show(gs-g4),
                 first_omitted_ratio=show((gs-g4)/d**6),resolvent=[])
        for shift in map(D,["0","0.001","0.25","0.6"]):
            q,beta,mean,cost=trial(d,gs,shift,counts,worst)
            rec["resolvent"].append(dict(shift=str(shift),q=q,beta=beta,R=mean,KS=cost))
        tests.append(rec)
    return dict(totals=totals,exact_series=series,decimal_digits=getcontext().prec,
                root_divisor=str(DEN),identity_checks=counts,
                largest_abs_residual={k:format(v,".4E") for k,v in worst.items()},
                contrast_samples=tests)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write")
    data=audit()
    dest=ROOT/"weak.json"
    if sys.argv[1:]:
        dest.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(dest.read_bytes())
    print("Weak-contrast checks",sum(data["identity_checks"].values()))
