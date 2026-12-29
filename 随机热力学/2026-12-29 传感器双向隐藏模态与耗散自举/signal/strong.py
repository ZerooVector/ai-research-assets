"""Checks of the strong-signal continuation and its limiting polynomial."""
from audit import I, Q, root, critical, atanh, pos, view, audit_at, ROOT
import csv
import json
import sys


def endpoint_identity():
    """Algebra at w=-1 and derivative at w=-y. Use d=(1-t²)/(1+t²)."""
    count=0
    # Nonphysical signed data are permitted here. The comparisons test
    # changes of basis, not the positivity proof.
    for i in range(1,14):
        u=Q(i,15)
        d=(1-u*u)/(1+u*u)
        s=2*u/(1+u*u)
        r=s*s
        assert s*s+d*d==1
        for j in range(1,8):
            y=Q(j,8)
            for m in range(8):
                H,F,L,U,V,C,D,n=[Q(m==l) for l in range(8)]
                if m in (3,4):n=Q(2,3)
                # U=I1, V=I2, C=sqrt(C1*C2)
                Z=H+D-C
                b=F+n*(U+d*V)/2
                a0=b-Z
                b1=2*d*(F-H)-2*r*L+n*(d*U+V)
                c2=2*(2-D)+b-2*H+Z
                e=8*d/3
                f=2*(1+s)/3
                leading=Q(2,3)-2*(D-1)/s+s/(1+d)*(2*(F-H+(1+d)*L)+n*(U-V)+Q(8,3))
                grad=(2*(d-y)*(F-H)-2*r*L+2*y*(C+D-4)+8*d*y*y-8*(1+s)*y**3/3
                      +n*((1+d)*(1-y)*(U+V)-(1-d)*(1+y)*(U-V))/2)
                assert leading*s==a0-b1+c2-e+f
                assert grad==b1-2*c2*y+3*e*y*y-4*f*y**3
                count+=1
    return count



def initial_widths():
    rows=[]
    for k in [2,3,4,5,6,8,10,12]:
        d=I(1)-I(1)/10**k
        g=root(d)
        rem=atanh(d/g)/d-g/(g**2-d**2)
        r=1-d*d
        arg=1-4*d**2*(g+1)*(g+d**2)/(g**2-d**2)**2
        row=dict(k=k,radicand=view(arg,22))
        if arg.lo<0:
            row.update(status="negative lower endpoint of radicand")
        else:
            q,n=critical(g,d)
            u=2*(g+d*d)/((g**2-d*d)*(1+r*(atanh(d)/d+rem)))
            Z=g**2+2*g+d*d+2*g*r*u-u**2*d*d*r
            s=r.sqrt()
            alt=s*(s*atanh(d)/d+s*(rem-d*d*u**2/(g**2-d*d)))/Z
            v=n-alt
            row.update(difference_units=[v.lo,v.hi],status="width check passed"
                       if v.lo<=0<=v.hi and Q(abs(v.lo)+abs(v.hi),I.unit)<Q(1,10**12) else "inconclusive width")
        rows.append(row)
    return rows


def precise_atanh(x):
    def ln(s):
        shift=0
        while s.lo>2*I.unit:
            s=s/2
            shift+=1
        return log_unit(s)+shift*log_unit(I(2))
    def log_unit(s):
        u=(s-1)/(s+1)
        assert 0<=u.lo and 3*u.hi<=I.unit+9
        h=0
        for j in range(56,-1,-1):
            h=I(1)/(2*j+1)+u*u*h
        return 2*u*h+I.make(0,(2*u**115/(115*(1-u**2))).hi)
    return ln((1+x)/(1-x))/2


def tight_root(d):
    unit=10**35
    z=d*d
    x=precise_atanh(d)
    def value(a):
        g=I(Q(a,unit))
        W=g*g-z
        m=(1-z)*((x+precise_atanh(d/g))/d-g/W)
        return m*m+4*z*(1+g)*(g+z)/W**2-1
    lo,hi=2*unit,3*unit
    while hi-lo>1:
        k=(lo+hi)//2
        if value(k).lo>0:lo=k
        else:hi=k
    pos(value(lo),-value(hi))
    return I(Q(lo,unit),Q(hi,unit))


def probe(d):
    G=tight_root(d)
    q,n=critical(G,d)
    W=G**2-d**2
    z=d**2
    r=1-z
    s=r.sqrt()
    rem=precise_atanh(d/G)/d-G/W
    sx=s*precise_atanh(d)/d
    m=s*(sx+s*rem)
    u=2*(G+z)/(W*(1+m))
    Z=G**2+2*G+z+2*G*r*u-u**2*z*r
    rt=(G-u*z)*2*(u+1)/Z
    nu=(sx+s*(rem-z*u**2/W))/Z
    delta1=1-q-r*rt
    delta2=n-s*nu
    for v in (delta1,delta2):
        assert v.lo<=0<=v.hi and Q(abs(v.lo)+abs(v.hi),I.unit)<Q(1,10**12)
    pos(rt,nu)
    return dict(d=view(d,12),s=view(s),gs=view(G,35),q=view(q,16),n=view(n,16),
                leading_q=view(rt,12),scaled_n=view(nu,12),
                charge=view(2*d*(precise_atanh(d)+precise_atanh(d/G)),14))


def go():
    with (ROOT/"strong.csv").open(newline="",encoding="utf8") as f:
        rows=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert len(rows)==2
    for a in rows:
        t=a["s_cells"]
        k=110000//a["kstep"]+1
        n=110000//a["inner_step"]
        assert t*a["sstep"]==200000 and (k-1)*a["kstep"]==n*a["inner_step"]==110000
        assert a["near_boxes"]==t*n and a["thin_boxes"]*a["sstep"]==62500*n
        sites=a["sites"]
        assert sites==2*t*k and a["local"]==3*sites and a["depth"]<48
        assert a["rectangles"]==2*a["leaves"]-27*sites
        assert a["polynomials"]==a["rectangles"]+81*sites
        assert all(v>0 for v in a.values())
    original=initial_widths()
    direct=[audit_at(dict(dn=0,speed=100,cut=300,roof=330),d,I(k),root(d))
            for d in [I(1)-I(1)/10**i for i in (2,3,4,5)]
            for k in (Q(0),Q(11,100))]
    saved=I.unit
    try:
        I.unit=10**54
        tests=[probe(I(1)-I(1)/10**k) for k in [2,3,4,5,6,8,10,12]]
    finally:
        I.unit=saved
    return dict(initial_unit="1e-22",initial=original,recheck_unit="1e-54",tests=tests,direct=direct,exact_expansions=endpoint_identity(),
                summed_polynomials=sum(a["polynomials"] for a in rows),
                summed_near_boxes=sum(a["near_boxes"] for a in rows))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("use normal mode")
    path=ROOT/"strong.json"
    obj=go()
    data=json.dumps(obj,indent=2,ensure_ascii=False)+"\n"
    if sys.argv[1:]:
        path.write_text(data,encoding="utf8",newline="\n")
    else:
        assert path.read_text(encoding="utf8")==data
    print(obj["summed_polynomials"],obj["exact_expansions"])
