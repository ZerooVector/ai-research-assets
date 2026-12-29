"""Independent, decimal interval cross-checks of the folded counting bound."""
import csv
import json
import sys
from pathlib import Path
from fractions import Fraction as Q
from itertools import product
from math import ceil

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from count_audit import lni
from count_tilt import I, view, pos, critical

if not __debug__:
    raise RuntimeError("run without -O")


def atanh(x):
    return lni((1+x)/(1-x))/2


def root(d):
    """Bracket the zero without reusing C#'s implicit derivative or logs."""
    z=d*d
    r=1-z
    x=atanh(d)
    def val(j):
        g=I(Q(j,10**18))
        W=g*g-z
        m=r*((x+atanh(d/g))/d-g/W)
        return m*m+4*z*(1+g)*(g+z)/W**2-1
    lo,hi=2*10**18,3*10**18
    while hi-lo>1:
        k=(hi+lo)//2
        y=val(k)
        if y.lo>0:
            lo=k
        elif y.hi<0:
            hi=k
        else:
            lo,hi=k-1,k+1
            break
    pos(val(lo),-val(hi))
    return I(Q(lo,10**18),Q(hi,10**18))


def audit_at(row,d,dk,G):
    z=d*d
    r=1-z
    s=r.sqrt()
    x0=atanh(d)
    a,b=1-d,1+d
    q0,n0=critical(G,d)
    q=q0+4*r*dk/5
    n=n0-row["dn"]*dk/1000
    g=G+dk
    h=g+1
    t,f=g+d,g-d
    W=f*t
    X=(x0+atanh(d/g))/d
    P=(g+q)/W
    E=g*P-1
    beta=n*W
    J=h*P-1+n*r
    D=1+r*(X-P-n)
    lam=q-1
    B0=1+X-P
    alpha=-B0-P
    eta=1+g*P-B0
    offset=2*D+J*(1-g)+lam
    A0=P*d-atanh(d/g)
    Bstar=(2*h+lam)/(1-beta)
    K=2*h-r+beta*r+lam*Bstar
    L=(Bstar-b)/f
    S=J+lam*(L-1)/t
    speed=I(Q(row["speed"],100))
    cut=I(Q(row["cut"],100))
    roof=I(Q(row["roof"],100))
    pos(q,1-q,n,1-beta,K,S,roof-L)
    err=0
    def zero(*args):
        nonlocal err
        for v in args:
            assert v.lo<=0<=v.hi,view(v,21)
            err=max(err,-v.lo,v.hi)
    zero(alpha+eta+(P+n*h)*r+offset-J+n*r+2*z*X,
         (1-L)/t+P+n*Bstar,Bstar-b-f*(1+t*(P+n*h)/(1-beta)))
    def weights(v,A,Z):
        qm=alpha+P*v-Z
        qp=eta+(v-2*h-lam)*A+Z
        C=((2*h-r+beta*r+lam*v)*A-J*v+offset)/2
        return v,A,qm,qp,C

    def outside(x,post):
        # Integrate Z' = 2 theta - A directly (trapezoid for the affine A).
        fine=[(I(0),x,I(1))] if not post else [(I(0),cut,I(1)),(cut,x,speed)]
        low,high=a,b
        low_A,high_A=1/t,1/f
        low_Z=-lni(t/W.sqrt())
        high_Z=-lni(f/W.sqrt())
        for u,v,tau in fine:
            dx=f*(v-u)
            dy=-t*tau**2*(v-u)
            new_h=high_A+dx*(tau/f)**2
            new_l=low_A+dy*(1/(t*tau))**2
            high_Z+=dx*(2*tau/f-(high_A+new_h)/2)
            low_Z+=dy*(2/(t*tau)-(low_A+new_l)/2)
            high_A,low_A=new_h,new_l
            high+=dx
            low+=dy
        i=weights(high,high_A,high_Z)
        j=weights(low,low_A,low_Z)
        w=x-cut if post else I(0)
        y=x+(speed**2-1)*w
        sig=((speed-1)**2-(speed**2-1)*cut/2)*w
        u,v=(t*y-f*x)/2,(t*y+f*x)/2
        inc=P*v-(x+y)/2+sig
        H=J*u+lam*(x*y+x-y)/2
        F=q*x*y/2-d*sig
        ell=inc+n*(v-d*u)
        zero(h-W*high_A-low,h-W*low_A-high,high-b-f*x,low-a+t*y,
             i[4]-D-H,j[4]-D-H,i[2]-j[3],i[3]-j[2],
             (i[2]-i[3])/2-A0-inc,-(i[2]+i[3])/2-B0-P*u+(x*y+x-y)/2)
        pos(i[4],j[4])
        return [(i,j,(u,v,H,F,ell)),
                (j,i,(u,-2*d-v,H,F+2*d*(A0+inc),-2*(A0+n*d)-ell-2*n*d*u))]
    def middle(w):
        high=b-2*d*w
        low=h-W/(h-high)
        i=weights(high,1/(h-high),-lni((h-high)/W.sqrt()))
        j=weights(low,1/(h-low),-lni((h-low)/W.sqrt()))
        x=-2*d*w/f
        e=t*x*x/(2*(1-x))
        N=-lni(1-x)-x
        u,v=d*x+e,g*x+e
        H=J*u
        F=(q-d)*x*x/(2*(1-x))+d*N
        ell=(E+n*(g-z))*x+(P+n*a)*e-N
        zero(high-b-v+u,low-a+v+u,i[4]-D-H,j[4]-D-H,i[2]-j[3],i[3]-j[2])
        return i,j,(u,v,H,F,ell)
    # Both formulas at the break, checked separately. The artificial
    # continuation to roof is used only in the quartic inequality.
    tests=[middle(I(Q(k,4))) for k in range(5)]
    for x in [I(0),I(Q(3,100)),cut/2,cut]:
        tests.extend(outside(x,False))
    for x in [cut,(cut+roof)/2,roof]:
        tests.extend(outside(x,True))
    assert len(tests)==19
    if (L-cut).lo>0:
        tail=outside(L,True)
    else:
        pos(cut-L)
        tail=outside(L,False)
    end=tail[1][0]
    zero(end[1]-(1-L)/t,h-W*end[1]-Bstar,lam*end[1]-J+S)
    checks=0
    for (p,_,i),(_,v,j) in product(tests,repeat=2):
        U1,V1,H1,F1,T1=i
        U2,V2,H2,F2,T2=j
        H=(H1+H2)/2
        F=(F1+F2)/2
        Z=((D+H1).sqrt()-(D+H2).sqrt())**2/2
        A=U1*U2+V1*V2
        B=U1*V2+V1*U2
        base=F+n*(A+d*B)/2
        a0=base-Z
        b1=2*d*(F-H)-r*(T1+T2)+n*(d*A+B)
        c2=2*(2-D)+base-2*H+Z
        for w in [-d/(1+s),-d/(2*(1+s)),I(0),I(Q(2,7)),I(1)]:
            den=1+2*d*w+w*w
            bias=d*(1+w*w)+2*w
            R=(den+bias)/2
            T=(den-bias)/2
            forward=R*(p[3]+v[2]+n*(h-W*p[1])*v[0]+n*r)
            reverse=T*(v[3]+p[2]+n*(h-W*v[1])*p[0]+n*r)
            direct=(forward+reverse)/2+(1-w*w)*(p[4]*v[4]).sqrt()
            direct+=bias*(x0+2*w)+2*d*w**3/3+2*(1+s)*w**4/3
            quartic=a0+w*(b1+w*(c2+w*(8*d/3+2*(1+s)*w/3)))
            zero(direct-quartic)
            checks+=1
    assert err<10**12,err
    return dict(d=view(d,4),gs=view(G,18),g=view(g,18),q=view(q),n=view(n),
                beta=view(beta),lambda_=view(lam),U=view(2*z*X,16),KS=view(K*S,12),
                reference=view((Bstar-1)/K,12),C_at_cutoff=view(end[4],12),
                tested=checks,err_units=err)

def run():
    with (ROOT/"range.csv").open(encoding="utf8",newline="") as f:
        rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(rows)==8 and rows[0]["d0"]==400 and rows[-1]["d1"]==980
    first=400
    count=0
    samples=[]
    for row in rows:
        l,r,k=row["d0"],row["d1"],row["kmax"]
        assert l==first<r
        first=r
        assert row["boxes"]==2*(r-l)*ceil(Q(k,4))
        sites=(1+ceil(Q(1000*(r-l),row["dstep"])))*(1+ceil(Q(1000*k,row["kstep"])))
        assert row["sites"]==sites and row["local"]==3*sites
        assert row["rectangles"]==2*row["leaves"]-27*sites
        assert row["polynomials"]==row["rectangles"]+81*sites
        assert all(v>0 for v in row.values()) and row["depth"]<=48
        for signal,rise in ((l,0),((l+r)//2,k//2),(r,k)):
            d=I(Q(signal,1000))
            G=root(d)
            result=audit_at(row,d,I(Q(rise,1000)),G)
            count+=result["tested"]
            samples.append(result)
    keys=["boxes","near_checks","sites","local","rectangles","leaves","polynomials"]
    totals={k:sum(row[k] for row in rows) for k in keys}
    return dict(totals=totals,decimal_unit="1e-22",direct_checks=count,
                max_error_units=max(s["err_units"] for s in samples),samples=samples)


if __name__=="__main__":
    assert sys.argv[1:] in ([],["--write"])
    result=run()
    report=ROOT/"audit.json"
    data=json.dumps(result,indent=2,ensure_ascii=False)+"\n"
    if sys.argv[1:]:
        report.write_text(data,encoding="utf8",newline="\n")
    else:
        assert report.read_text(encoding="utf8")==data
    print(result["totals"],result["direct_checks"],result["max_error_units"])
