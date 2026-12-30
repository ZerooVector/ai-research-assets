"""Verify the full interpolation domains, even in the limit of coinciding states."""
from interval import a,I,S,J,G,t,H,D,point,variables,text
from envelope import envelope,center,outer,hessian,supports
from station import station
from math import log
from collections import Counter
from time import perf_counter

# Only conjectured coefficients. No accuracy of a previous optimization is assumed.
table="""
-.42 -16.741158889 14.616225253 46.434182912
-.4 -16.680163676 14.363133720 46.447000537
-.38571 -16.63753 14.18177 46.45484
-.31143 -16.42359 13.22696 46.46545
-.23714 -16.23321 12.27218 46.47827
-.16286 -16.07073 11.32711 46.52425
-.08857 -15.91500 10.36972 46.53299
-.01429 -15.78743 9.42738 46.59653
.13429 -15.56424 7.53653 46.71461
.28286 -15.37723 5.64472 46.83431
.43143 -15.22948 3.76498 47.00312
.58 -15.08049 1.88433 47.08995
.73 -15.01316 -.15685 47.07470
1.106 -14.90872 -5.42144 47.07
"""

def domains(X):
    rows=[list(map(I,line.split())) for line in table.strip().splitlines()]
    near,gl,gr=supports(X)
    yield I(I('-1.577').l,rows[0][0].h),near,gl,gr
    for (l,*u),(r,*v) in zip(rows,rows[1:]):
        def q(f,l=l,r=r,u=u,v=v):
            return [a+(f-l)*((b-a)/(r-l)) for a,b in zip(u,v,strict=True)]
        yield I(l.l,r.h),q,None,None

def cut(s):
    m=s.mid().l
    assert s.l<m<s.h
    return I(s.l,m),I(m,s.h)

def radius(x):
    return (x.h-x.l+1)//2

def split(x,s):
    return [(l,s) for l in cut(x)] if s is None or radius(x)>radius(s) else [(x,l) for l in cut(s)]

def width(x):
    return (x.h-x.l)/S

def constant(f,s,A,B):
    # Floating-point proposal U. A bad value can only make the bound worse.
    d=f-s
    G0=-2*s-19/21*(1+s*s)
    t0=1-19/21*s
    if d==0 or G0*d<=0 or t0<=0:
        return 0
    lo=-t0
    hi=G0/d
    C=B-d*A
    for _ in range(50):
        j=(lo+hi)/2
        r=1+j/t0
        q=1-j*d/G0
        if r<=0 or (q>0 and 1/r-1/q-log(r/q)>C):
            lo=j
        else:
            hi=j
    return -j/G0

def pick(x,s,q):
    A,B,_=q(x.mid())
    u=constant(float(x),float(s),float(A),float(B))
    u=point(round(u*10**10)*(S//10**10))
    return u if (1+(x-s)*u).l>S//100 else I(0)

def regular(f,s,q,K,u):
    A,B,m=q(f)
    d=f-s
    z=1+d*u
    V=B-d*A+H(z)
    return G(s)*(A-d*u*u/z)-m*s-K-t(s)*envelope(V)

def value(x,s,kind,q,K,u):
    if s is None:
        return center(x,q,K)
    if kind=='corner':
        A,B,m=q(x)
        return G(s)*A-m*s-K-t(s)*envelope(B+(s-x)*A-4)-G(s)/(x-s)*envelope(I(-4))
    if kind=='ratio':
        A,B,m=q(x)
        return G(s)*A-m*s-K-t(s)*envelope(B+(s-x)*A+H(u))-G(s)/(x-s)*D(u)
    if kind=='near':
        return outer(x,s,q,K,u)
    return regular(x,s,q,K,u)

def prove_box(x,s,kind,q,K,u):
    args=[x] if s is None else [x,s]
    a=variables(args)
    v=value(a[0],a[1] if s is not None else None,kind,q,K,u)
    if v.p.l>0:
        return v.p.l
    lo=value(x.mid(),s.mid() if s is not None else None,kind,q,K,u).l
    return lo-sum((radius(h)*g.absmax()+S-1)//S for h,g in zip(args,v.g,strict=True))

def proof(k,X,verbose=False):
    K=X[6]
    x0,y0,z0=X[:3]
    l=I('-1.577')
    r=(-1+(1-a*a).root())/a
    v=I('1.106')
    assert l.h<(-1/a).l and G(l).h<0
    assert r.l>(-1/a).h and r.h<0 and v.l>(1/a).h
    end=(None,I(l.l,r.h),I(a.l,(1/a).h))[k]
    ref=(x0,y0,z0)[k]
    window=S//10000
    Hs=hessian(X,k,window,window)
    assert Hs[0].l>0 and Hs[-1].l>0
    counts=Counter()
    start=perf_counter()
    weakest=10**100
    depth=0
    for index,(Xr,q,gl,gr) in enumerate(domains(X)):
        st=[(Xr,end,0)]
        fun=(None,gl,gr)[k]
        while st:
            x,s,h=st.pop()
            counts['boxes']+=1
            if verbose and counts['boxes']%5000==0:
                print(k,index,counts['boxes'],float(x),None if s is None else float(s),round(perf_counter()-start,2),flush=True)
            depth=max(depth,h)
            if (k==1 and s.l>=x.h) or (k==2 and s.h<=x.l):
                counts['ordered']+=1
                continue
            xx=(x-x0).absmax()
            yy=0 if k==0 else (s-ref).absmax()
            if index==0 and max(xx,yy)<=window:
                counts['local']+=1
                continue
            if k==0:
                kind,u='center',None
            elif k==1 and G(s).l<=0 and x.l>s.h+S//1000 and s.h>I('-.8').l and G(s).h*20<=x.l-s.h:
                kind,u='corner',None
            elif fun and max(xx,yy)<=S//50:
                kind,u='near',fun
            else:
                kind,u='split',pick(x,s,q)
                if k==2 and s.l-x.h>S//10:
                    kind,u='ratio',1+(x.mid()-s.mid())*u
            lo=prove_box(x,s,kind,q,K,u)
            if lo>0:
                counts[kind]+=1
                weakest=min(weakest,lo)
                continue
            if h>=65:
                raise ArithmeticError((k,index,kind,float(x),float(s) if k else None,lo/S))
            st.extend((a,b,h+1) for a,b in split(x,s))
    counts['depth']=depth
    assert counts['local'] and counts['boxes']<5000000
    print(k,counts,'min',weakest/S,'seconds',round(perf_counter()-start,1),flush=True)
    return dict(counts=dict(counts),least_certified_margin=text(weakest),local_radius=text(window),
                hessian=[[text(v.l),text(v.h)] for v in Hs])

if __name__=='__main__':
    import sys
    X,_=station()
    for k in map(int,sys.argv[1:]):
        proof(k,X,True)
