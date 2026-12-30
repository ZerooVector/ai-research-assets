"""Analytic upper envelopes for the cost conjugate and the support functions."""
from interval import a,t,G,H,D,I,J,S,point,variables
from math import log,exp
from functools import lru_cache

@lru_cache(4096)
def bracket(B):
    if B==0:
        return I(1)
    r=B/S
    d=-log(1+r) if r>0 else -r-1
    for _ in range(9):
        w=exp(-d)
        d+=(w-1-d-r)/(w+1)
    guess=round(exp(d)*S)
    pad=guess//10**13+1
    l,h=point(guess-pad),point(guess+pad)
    assert l.l>0 and H(l).l>B and H(h).h<B
    return I(l.l,h.h)

def pair(B):
    lo=bracket(B.h)
    hi=bracket(B.l)
    y=I(lo.l,hi.h)
    right=D(lo)
    left=D(hi)
    d=I(0 if B.l<=0<=B.h else max(0,min(left.l,right.l)),max(left.h,right.h))
    return d,1-y

def envelope(B):
    if type(B)==I:
        return pair(B)[0]
    if type(B.p)==I:
        d,u=pair(B.p)
    else:
        k,u=pair(B.p.p)
        y=1-u
        d=J(k,[u*b for b in B.p.g])
        u=J(u,[y*y/(1+y)*b for b in B.p.g])
    return J(d,[u*b for b in B.g])

def supports(X):
    x,y,z,A,B,m,K,u,v,w,b,c,e=X
    def line(s,o):
        j=t(s)*(o-1)
        p=G(s)/(x-s)
        dy=p/(x-s)*D(1-j/p)-A*j
        return (G(s)+(s-x)*j,j,-s,-dy)
    g,h,_,r=line(y,v)
    i,j,_,s=G(x),t(x)*(u-1),-x,2*(1+a*x)*A-a*D(u)+m
    l=I(4)
    k=(y*(s-i*l)-x*(r-g*l))/(y*j-x*h)
    n=(i*l+j*k-s)/x
    M=(I(-3),I('-.783'),I('-2.057'))
    def near(q):
        d=q-x
        return [b0+d*(b1+d*b2) for b0,b1,b2 in zip((A,B,m),(l,k,n),M,strict=True)]
    def endpoint(q,s0,o,gradient):
        p=G(s0)/(x-s0)
        q0=1-t(s0)*(o-1)/p
        base=H(q0)/(x-s0)
        g,h=map(I,gradient)
        return lambda f,s:base+(f-x)*g+(s-s0)*h
    return near,endpoint(x,y,v,('4.612','-3.217')),endpoint(x,z,w,('4.223','-1.816'))

def center(f,q,K):
    A,B,m=q(f)
    return G(f)*A-m*f-K-t(f)*envelope(B)

def outer(f,s,q,K,g):
    A,B,m=q(f)
    base=G(s)*A-m*s-K
    if g is None:
        return base-t(s)*envelope(B+(s-f)*A)
    W=(f-s)*g(f,s)
    R=B+(s-f)*A+W
    return base-t(s)*envelope(R)-G(s)/(f-s)*envelope(W)

def hessian(X,k,r,s):
    x,y,z,A,B,m,K,u,v,w,b,c,e=X
    near,gl,gr=supports(X)
    p=x.plusminus(r)
    t0=(x,y,z)[k]
    if k==0:
        f,=variables(variables([p]))
        v=center(f,near,K)
        return [v.g[0].g[0]]
    i,j=variables(variables([p,t0.plusminus(s)]))
    v=outer(i,j,near,K,(gl,gr)[k-1])
    xx,xy=v.g[0].g
    yx,yy=v.g[1].g
    return [xx,xy,yy,xx*yy-xy.sq()]

if __name__=='__main__':
    from station import station
    X,_=station()
    for k in range(3):
        for s in [1,2,3,4,5,6]:
            print(k,s,[(v.l/S,v.h/S) for v in hessian(X,k,S//10**s,S//10**s)])
