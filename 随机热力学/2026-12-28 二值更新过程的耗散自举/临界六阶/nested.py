"""Exact finite models on and below the tangent, including chi approximately a^3."""
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from pathlib import Path
import json
import sys
from ray import inner, realize, cost, ln_small, grid, enc, interval, digest
from reverse import audited

here=Path(__file__).resolve().parent


def threshold(a):
    def sign(h):
        c=h-2*a
        l0,r0=ln_small(a)
        l1,r1=ln_small(2*a/h)
        def b(u,v):
            return 2/c-2/(1-a*a)-Q(2*u+v,2*grid*a)
        low=b(r0,r1)
        high=b(l0,l1)
        assert low<high<0
        C=8*a/c**2
        k=2*(1-a)/(1+a)
        t=(1-a)**2/2
        return -C-k*high-t*low**2,-C-k*low-t*high**2
    g=10**45
    low,high=3*g,4*g
    assert sign(Q(low,g))[1]<0<sign(Q(high,g))[0]
    while high>low+1:
        t=(low+high)//2
        l,r=sign(Q(t,g))
        if r<0:
            low=t
        else:
            assert l>0
            high=t
    h=Q(low,g)
    assert sign(h)[1]<0<sign(h+Q(1,g))[0]
    return h,h+Q(1,g)


def dec(y):
    return D(y.numerator)/D(y.denominator)


def guess(a,h,xs,ms):
    # Candidate generation only. All validation uses the repaired rational model.
    a,h=map(dec,[a,h])
    xs,ms=list(map(dec,xs)),list(map(dec,ms))
    d1=1/(h*h)+1
    A=-((1+a)/(1-a)).ln()-2*a/(1-a*a)-((h+2*a)/(h-2*a)).ln()/2
    B=2*a*a/(1-a*a)-(h*h-4*a*a).ln()/2
    def v(x):
        t=1-a*x
        b=(h+2*a*x).ln()+A*x+B
        u=D(1)
        for _ in range(18):
            dif=(u.ln()+1-1/u+b)*u*u/(u+1)
            u-=dif
            if abs(dif)<D("1e-114"):
                break
        assert abs(u.ln()+1-1/u+b)<D("1e-109")
        return t*u
    def two(x):
        ul=(v(x)-1-a*x)/(a*a)
        b=x*x-1+a*x*ul
        return b,(ul-d1*b)/a
    terms=[two(x) for x in xs]
    m=1-sum(ms)
    w=-sum(x*y for x,y in zip(xs,ms))
    leftover=[sum(y*u[j] for u,y in zip(terms,ms)) for j in range(2)]
    def f(u,v0):
        left=(v0*m-w)/(v0-u)
        uu,vv=two(u),two(v0)
        return [left*uu[j]+(m-left)*vv[j]+leftover[j] for j in range(2)]
    l,r=D(-1),D(1)
    eps=D("1e-48")
    for _ in range(10):
        y,z=f(l,r)
        if max(abs(y),abs(z))<D("1e-86"): break
        dx,dy=f(l+eps,r),f(l,r+eps)
        J=(dx[0]-y)/eps,(dy[0]-y)/eps,(dx[1]-z)/eps,(dy[1]-z)/eps
        det=J[0]*J[3]-J[1]*J[2]
        l-=(J[3]*y-J[1]*z)/det
        r-=(J[0]*z-J[2]*y)/det
    assert max(map(abs,f(l,r)))<D("1e-80")
    def rational(x):
        g=10**70
        return Q(round(g*x),g)
    return rational(l),rational(r),[rational(t*v(x)) for x,t in zip(xs,ms)]


def tube(a,h,hc,n):
    lo,hi=[(v-h)/a for v in hc]
    assert 0<lo<hi
    chi=(lo+hi)/2
    trial=inner(n)
    x=[-1+i*trial["step"]*chi for i in range(1,n+1)]
    mu=[a/(3*i) for i in range(1,n+1)]
    l,r,alpha=guess(a,h,x,mu)
    assert l<x[0]<x[-1]+chi<r
    def endpoints(vals,q):
        v=1-sum(vals)
        u=q-sum(y*t for y,t in zip(x,vals))
        p=(r*v-u)/(r-l)
        return [p]+vals+[v-p]
    z=[l]+x+[r]
    m= endpoints(mu,Q(0))
    al=endpoints(alpha,a)
    w=realize(a,h,z,m,al)
    reference,chain,diff=cost(a,h,w)
    assert diff[0]>0
    ratio=enc(diff[0]/(a**6*hi**3),diff[1]/(a**6*lo**3),15)
    assert Q(ratio[1])-Q(ratio[0])<Q(1,10**12)
    row=dict(a=a,h=h,phases=n+2,chi=enc(lo,hi,36),left=l,right=r,
             alpha_inside=alpha,peak=interval(w["peak"],5),sha256=digest(w),
             F2=enc(*reference,75),trial=enc(*chain,75),F2_minus_trial=enc(*diff,75),
             over_a6=enc(diff[0]/a**6,diff[1]/a**6,55),ratio=ratio,
             over_a9=enc(diff[0]/a**9,diff[1]/a**9,48),target=trial["gain"])
    audited(a,h,z,m,al,row)
    return row


def run():
    data=[]
    for j in (2,3,4):
        a=Q(1,10**j)
        hc=threshold(a)
        tangent=3+8*a/3
        for label,h in [("tangent",tangent),("below",tangent-a*a),
                        ("close",hc[0]-a**4)]:
            trials=[tube(a,h,hc,i)for i in (1,2,4,8,16)]
            assert all(Q(v["ratio"][1])<Q(w["ratio"][0]) for v,w in zip(trials,trials[1:]))
            data.append(dict(a=a,h=h,case=label,Qstar_root=hc,tests=trials))
            print(a,label,trials[0]["ratio"][0],trials[-1]["ratio"][0],flush=True)
    return data


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    with localcontext() as ctx:
        ctx.prec=125
        out=run()
    content=json.dumps(out,indent=2,default=str)+"\n"
    path=here/"nested.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content
