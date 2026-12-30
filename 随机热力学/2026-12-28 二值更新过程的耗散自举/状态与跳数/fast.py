"""Two-variable Bernstein verifier for the exact edge remainder."""
import json
from math import isqrt
from fractions import Fraction as Q
from functools import lru_cache
from local_rate import prove
import sys
from collections import Counter
from time import perf_counter

S=10**24
def controls(a,b=0,c=0,d=0):
    return a,a+b/3,a+(2*b+c)/3,a+b+c+d

def scaled(row):
    return [tuple(round(t*S) for t in col) for col in zip(*row,strict=True)]

def segment(c,u,w):
    x,h,F,R,a,b,d,p,q,r,s,f=c
    c0=x+h*u
    c1=h*w
    h0=F+R*u
    h1=R*w
    a0=a+u*(b+u*d)
    a1=w*(b+2*u*d)
    a2=d*w*w
    b0=p+u*(q+u*(r+u*s))
    b1=w*(q+u*(2*r+3*u*s))
    b2=w*w*(r+3*s*u)
    b3=s*w**3
    return scaled([controls(c0,c1),controls(h0,h1),controls(h0*h0,2*h0*h1,h1*h1),
                   controls(a0,a1,a2),controls(c0*a0,c1*a0+c0*a1,c1*a1+c0*a2,c1*a2),
                   controls(b0,b1,b2,b3)])

def feasible(A,B,C,fee=0):
    if fee:
        A+=fee//2
        B+=fee//2
    if A<0 or B<0:
        return False
    if C>=0 or C*C<=4*A*B:
        return True
    if A==0:
        return False
    h=isqrt(B*B+16*A*S)
    v=isqrt(((h-B)*S)//8)
    if 3*C*S*S+6*B*v*S+16*v**3>=0:
        return True
    r=isqrt((B-A)**2+16*A*S)
    u=isqrt(2*A*S*S//(A+B+r+1))
    w=isqrt(2*A*S*S//(A+B+r))+1
    low=C+A*S//w+B*u//S
    t=u
    for i in range(3,34,2):
        t=t*u*u//(S*S)
        low+=4*t//i
        if low>=0:
            return True
    return False

def verify(data,eps,fee,verbose=False,limits=(),speed=False):
    tic=perf_counter()
    cells=[]
    result=prove(data,eps,cells)
    offsets=[Q(0)]
    for c in cells:
        offsets.append(offsets[-1]+c[-1])
    assert fee>0 and fee*S%1==0
    QF=Q
    assert not speed or not limits
    assert not "price" in data
    count=Counter()
    PREC=10**6
    @lru_cache(None)
    def parts(i,u,n):
        c=cells[i]
        assert 0<=u<n
        left=offsets[i]+c[-1]*u/n
        right=offsets[i]+c[-1]*(u+1)/n
        pts=segment(c,Q(u,n),Q(1,n))
        assert all(abs(t)<S*1000 for col in pts for t in col)
        H=[v[1] for v in pts]
        assert min(H)>S and max(H)<4*S
        return (pts,left,right,isqrt(S*(min(H)-1)),isqrt(S*(max(H)+1))+1,c[0]+c[1]*u/n,c[0]+c[1]*(u+1)/n)
    def check(P,Q):
        p,low,_,l0,h0,_,xr=P
        q,_,high,l1,h1,yl,_=Q
        t=next((limit for pt,limit in limits if (xr<=pt if pt<0 else yl>=pt)),None)
        pay=int(fee*S/t) if t else int(fee*S/QF('.906'))
        if speed:
            pay=0
        if high-low<=QF(pay,S):
            count['direct']+=1
            return True
        den=(l0+l1)**2
        big=(h0+h1)**2
        for x,H,H2,A,AX,U in p:
            for y,F,F2,B,BY,V in q:
                xB=x*B
                yA=y*A
                n=(H2+F2)*S-2*H*F
                nlow=(n-PREC*S)*S//(big if n>=PREC*S else den)
                nhigh=-(-(n+PREC*S)*S//(den if n>=-PREC*S else big))
                a=(((AX+BY)*S-xB-yA)//S-nhigh-PREC)//4
                b=4*S+(nlow-H-F)//2+a-PREC
                c=pay+U-V+((BY-AX)*S+yA-xB)//(2*S)-PREC
                if not feasible(a,b,c,int(fee*S) if speed else 0):
                    return False
        count['bernstein']+=1
        return True
    depth=0
    def pair(i,a,b,j,c,d,k):
        nonlocal depth
        depth=max(depth,k)
        P=parts(i,a,b)
        R=parts(j,c,d)
        count['tested']+=1
        if check(P,R):
            return
        if k>=26:
            raise ArithmeticError((i,a,b,j,c,d,P[0][0][0]/S,R[0][0][0]/S))
        if i==j and a==c and b==d:
            for l,r in [(0,0),(0,1),(1,1)]:
                pair(i,2*a+l,2*b,j,2*c+r,2*d,k+1)
        elif cells[i][1]*d>=cells[j][1]*b:
            pair(i,2*a,2*b,j,c,d,k+1)
            pair(i,2*a+1,2*b,j,c,d,k+1)
        else:
            pair(i,a,b,j,2*c,2*d,k+1)
            pair(i,a,b,j,2*c+1,2*d,k+1)
    for i in range(len(cells)):
        for j in range(i,len(cells)):
            pair(i,0,1,j,0,1,0)
        if verbose and i%50==0:
            print(i,count,depth,parts.cache_info().currsize,round(perf_counter()-tic,1),flush=True)
    count['max_depth']=depth
    count['subintervals']=parts.cache_info().currsize
    result.update(fee=str(fee),counts=dict(count))
    parts.cache_clear()
    return result
