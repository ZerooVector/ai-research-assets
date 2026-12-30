"""Concave envelope, ordered nodes and exact finite-drive realizations."""
from fractions import Fraction as Q
from math import isqrt
import sys
from pathlib import Path
import json
from hashlib import sha256

here=Path(__file__).resolve().parent
places=86
grid=10**places
cut=93
zero=Q(0)
one=Q(1)


def fmt(u,prec):
    return ("-" if u<0 else "")+str(abs(u)//10**prec)+"."+str(abs(u)%10**prec).zfill(prec)


def enc(l,r,n=14):
    assert l<=r
    return [fmt((l*10**n)//1,n),fmt(-((-r*10**n)//1),n)]


def interval(q,n=14):
    return enc(q,q,n)


def obstacle(x,tau):
    return Q(4,81)*(1-x*x)*(-tau-Q(8,3)*x)


def crossing(tau):
    return min(one,max(-one,-Q(1,2)-Q(3,16)*tau))


def envelope_gain(tau):
    if tau>=Q(8,3):
        return zero
    if tau<=-8:
        return Q(16,10935)*(15*tau*tau+64)
    return (8-3*tau)**3*(3*tau**2+144*tau+3008)/44789760


def integrate(tau):
    y=crossing(tau)
    dx=[-Q(8,3),2*tau,8*one]
    energy=sum(c*d*(y**(i+j+1)-(-1)**(i+j+1))/(i+j+1)
               for i,c in enumerate(dx) for j,d in enumerate(dx))*Q(4,81)**2
    if -1<y<1:
        slope=-obstacle(y,tau)/(1-y)
        assert slope==Q(4,81)*sum(dx[i]*y**i for i in range(3))
        energy+=slope**2*(1-y)
    assert energy*Q(27,8)==envelope_gain(tau)


def mesh(tau,n):
    assert n>0 and tau<Q(8,3)
    t=crossing(tau)
    # n equal intervals on the strictly concave part.
    knots=[-1+(t+1)*j/n for j in range(n+1)]
    if t<1:
        knots.append(one)
    return knots


def slopes(tau,knots):
    return [(obstacle(v,tau)-obstacle(u,tau))/(v-u) for u,v in zip(knots,knots[1:])]


def coefficients(tau,knots):
    z=knots[1:-1]
    m=slopes(tau,knots)
    assert knots[0]==-1 and knots[-1]==1 and all(u<v for u,v in zip(knots,knots[1:]))
    c=[Q(81,64)*(u-v)/(1-x*x) for x,u,v in zip(z,m,m[1:])]
    assert not c or min(c)>0
    G=Q(27,8)*sum((v-u)*t*t for u,v,t in zip(knots,knots[1:],m))
    jumps=[Q(16,3)*Ci*(xi*xi-1) for Ci,xi in zip(c,z)]
    K=[Q(27,4)*m[0]]
    for val in jumps:
        K.append(K[-1]+val)
    assert K==[Q(27,4)*v for v in m]
    assert sum(t*(v-u) for t,u,v in zip(K,knots,knots[1:]))==0
    save=-sum(obstacle(x,tau)*j for x,j in zip(z,jumps))
    save-=Q(2,27)*sum(k*k*(v-u) for k,u,v in zip(K,knots,knots[1:]))
    assert save==G<=envelope_gain(tau)
    return c,G


def roots(m):
    l0,l1,l2,l3=m
    det=l2*l0-l1**2
    assert det>0
    S=(l3*l0-l2*l1)/det
    P=(l3*l1-l2**2)/det
    D=S*S-4*P
    assert D>0
    g=10**68
    q=Q(isqrt((D*g*g)//1),g)
    assert q*q<=D<(q+Q(1,g))**2
    return (S-q)/2,(S+q)/2


def recover(a,tau,knots,coef):
    h=3+tau*a
    assert 0<a<1 and h>2*a
    z=knots[1:-1]
    masses=[a*v for v in coef]
    m=[target-sum(q*w**j for q,w in zip(masses,z))
       for j,target in enumerate([one,zero,one,zero])]
    l,r=roots(m)
    z=[l]+z+[r]
    p0=(r*m[0]-m[1])/(r-l)
    mu=[p0]+masses+[m[0]-p0]
    t=[1-a*x for x in z]
    alpha=[m*(1+a*x+(1+1/h**2)*a*a*(x*x-1)) for x,m in zip(z,mu)]
    needed=1-sum(alpha[1:-1])
    moment=a-sum(x*y for x,y in zip(z[1:-1],alpha[1:-1]))
    alpha[0]=(r*needed-moment)/(r-l)
    alpha[-1]=needed-alpha[0]
    return realize(a,h,z,mu,alpha)


def realize(a,h,z,mu,alpha):
    t=[1-a*x for x in z]
    out=[v*w for v,w in zip(mu,t)]
    assert sum(mu)==sum(alpha)==sum(out)==1
    assert min(mu+alpha+out)>0 and sum(q*x for q,x in zip(alpha,z))==a
    assert sum(q*x for q,x in zip(mu,z))==0
    assert sum(q*w for q,w in zip(alpha,t))==1-a*a
    P=[]
    N=[]
    flux=acc=zero
    for i,x in enumerate(z):
        drift=mu[i]*(-h*x-a*(1+x*x))
        flux+=alpha[i]-out[i]
        acc+=drift
        if i==len(z)-1:
            assert flux==acc==0
            break
        dx=z[i+1]-x
        assert dx>0
        P.append(acc/dx)
        N.append(P[-1]-flux)
        acc=N[-1]*dx
    assert min(P+N)>0
    peak=max((u+v+w)/m for u,v,w,m in zip(P+[zero],[zero]+N,out,mu))
    return dict(z=z,mu=mu,alpha=alpha,d=out,P=P,N=N,peak=peak)


def ln_small(v):
    # Integer outward rounding of the first 93 terms of log((1+v)/(1-v)).
    assert 0<=v<=Q(1,3)
    l,r=(v*grid)//1,-((-v*grid)//1)
    lo=hi=0
    ll,rr=(v*v*grid)//1,-((-v*v*grid)//1)
    for i in range(1,2*cut,2):
        lo+=2*l//i
        hi+=-((-2*r)//i)
        l=l*ll//grid
        r=-((-r*rr)//grid)
        if r<=1:
            break
    # Also valid for early exits, r bounds grid*v^(i+2).
    hi+=-((-9*r)//(4*(i+2)))
    return lo,hi


ln2=ln_small(Q(1,3))


def je(u,v):
    if u<v:
        u,v=v,u
    n=0
    x=u/v
    while x>=2:
        x/=2
        n+=1
    l,h=ln_small((x-1)/(x+1))
    return (u-v)*Q(l+n*ln2[0],grid),(u-v)*Q(h+n*ln2[1],grid)


def cost(a,h,w):
    t1=je(1+a,1-a)
    t2=je(h/4+a/2,h/4-a/2)
    low=t1[0]+t2[0]
    high=t1[1]+t2[1]
    pairs=list(zip(w["alpha"],w["d"]))+list(zip(w["P"],w["N"]))
    parts=list(map(sum,zip(*(je(u,v) for u,v in pairs))))
    return (low,high),parts,(low-parts[1],high-parts[0])


def digest(w):
    m=sha256()
    for key in ("z","mu","alpha","d","P","N"):
        for x in w[key]:
            m.update(f"{x.numerator}/{x.denominator}\n".encode())
    return m.hexdigest()


def sample(a,tau,knots,coef):
    h=3+tau*a
    w=recover(a,tau,knots,coef)
    ref,trial,diff=cost(a,h,w)
    gains=enc(diff[0]/a**6,diff[1]/a**6,16)
    assert Q(gains[1])-Q(gains[0])<Q(1,10**14)
    return dict(a=a,h=h,phases=len(knots),F2=enc(*ref,67),trial=enc(*trial,67),
                F2_minus_trial=enc(*diff,67),over_a6=gains,
                peak=interval(w["peak"],5),sha256=digest(w))



def optimal_pair():
    # Rational approximations to the two internal breakpoints at tau=0.
    v=10**33
    left=-(one+Q(isqrt(53*v*v),v))/10
    return [-one,left,left+Q(1,5),one]


def loss(tau,lo,hi):
    mid=(hi+lo)/2
    dl=hi-lo
    return (Q(8,81)*(tau+8*mid))**2*dl**3/12+Q(32,81)**2*dl**5/180


def adapted(n):
    # Equal mass in (-x)^(2/3) dx on [-1,-1/2]. Rational bisection.
    def power(y,num,den):
        grid=10**34
        a,b=0,grid+1
        while b>a+1:
            m=(a+b)//2
            if Q(m,grid)**den<=y**num:
                a=m
            else:
                b=m
        return Q(a,grid)
    v=power(Q(1,2),5,3)
    z=[-power(1+(v-1)*i/n,3,5) for i in range(n)]
    return z+[-Q(1,2),one]


def inner(n):
    # Inner limiting problem on scaled distances from -1.
    length=Q(3,8*(2*n+1))
    pts=[i*length for i in range(n+1)]
    def f(t):
        return Q(8,81)*t*(1-Q(8,3)*t)
    m=[(f(y)-f(x))/(y-x) for x,y in zip(pts,pts[1:])]+[zero]
    c=[Q(81,128)*(t-u)/y for t,u,y in zip(m,m[1:],pts[1:])]
    assert c==[Q(1,3*i) for i in range(1,n+1)]
    val=Q(27,8)*length*sum(u*u for u in m)
    assert val==Q(1,486)*(1-Q(1,(2*n+1)**2))
    return dict(extra=n,step=length,gain=val,decimal=interval(val,17))


def run():
    samples=[]
    ray_data=[]
    for j in range(-112,46):
        tau=Q(j,10)
        integrate(tau)
        if tau>=Q(8,3):
            continue
        z=mesh(tau,11)
        p,G=coefficients(tau,z)
        ell=sum(loss(tau,x,y)for x,y in zip(z,z[1:]) if y<=crossing(tau))
        assert Q(27,8)*ell+G==envelope_gain(tau)
    for tau in map(Q,[-10,-8,-4,0,2]):
        ray_data.append(dict(tau=tau,contact=crossing(tau),gain=envelope_gain(tau)))
        for n in [2,4,16,64,125]:
            z=mesh(tau,n)
            p,G=coefficients(tau,z)
            trials=[sample(Q(1,10**i),tau,z,p) for i in [3,6,9]]
            assert all(Q(t["F2_minus_trial"][0])>0 for t in trials)
            samples.append(dict(tau=tau,intervals=n,gain=G,leading=interval(G,15),trials=trials))
    rates=[]
    for n in [2,4,8,16,32,64,128,256,512]:
        z=adapted(n)
        fixed=coefficients(zero,mesh(zero,n))[1]
        # At high counts compute the deficiency by local errors without
        # accumulating a common denominator for all individual slope jumps.
        rem=Q(27,8)*sum(loss(zero,u,v) for u,v in zip(z,z[1:]) if v<=-Q(1,2))
        assert 0<rem<envelope_gain(zero)-fixed
        rates.append(dict(n=n,uniform=interval(n*n*(envelope_gain(zero)-fixed),12),
                          adaptive=interval(n*n*rem,12)))
    z=optimal_pair()
    p,G=coefficients(zero,z)
    assert 0<Q(73984,2278125)-G<Q(1,10**61)
    assert G>Q(64,2187)
    pair=dict(knots=z,weights=p,gain=G,limit=Q(73984,2278125))
    pair["tests"]=[sample(Q(1,10**i),zero,z,p) for i in [3,6,9]]
    pair["generator_input"]=recover(Q(1,10**3),zero,z,p)
    return dict(ln_places=places,terms=cut,quadratic_root=10**68,
                identity_checks=158,rays=ray_data,networks=samples,m4=pair,rates=rates,
                inner=[inner(i) for i in [1,2,3,4,8,16,32,64,128]])


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    result=run()
    content=json.dumps(result,indent=2,default=str)+"\n"
    path=here/"ray.json"
    if sys.argv[1:]:
        path.write_text(content,encoding="utf8",newline="\n")
    assert path.read_text(encoding="utf8")==content
    print("rays",result["rays"])
    print("m4",result["m4"]["limit"],result["m4"]["tests"][-1]["over_a6"])
    print("high count",result["rates"][-1])
