"""Independent rational Bernstein checks against the full rate cone."""
from pathlib import Path
import sys
import json
from fractions import Fraction as Q
from math import isqrt
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'后续研究'))
from check import cone,S
from activity import h as hlow

GRID = 10**18


def cut(v):
    return Q(round(v*GRID),GRID)


def knots(r,cells):
    a = Q(19,21)
    lam,base = Q(r['lam']),Q(r.get('base',0))
    d = (3+lam)/a
    assert 0<=base<4 and lam>0
    x,H,al,ar,pl,pr = [[cut(v) for v in r[name]] for name in ('x','H','al','ar','pl','pr')]
    n = r['n']
    inc=[cut(v) for v in r.get("inc",[Q(0)]*n)]
    assert len(inc)==n and min(inc)>=0 and not base and lam==16
    assert n+1==len(x)==len(H) and min(H)>base and max(H)<4
    assert all(len(y)==n for y in (al,ar,pl,pr))
    x[0],x[-1] = -d,(d+a)/lam
    u,w,c,m,k,D = [cut(r['values'][name]) for name in 'uwcmkD']
    A,B = cut(r['A0']),cut(r['B0'])
    assert D>0
    repaired = clipped = 0
    points = []
    if 'price' in r:
        target=Q(r['target'])
        shift=Q(r['price'])*(1 if target>0 else -1)
        assert Q(r['price'])>0 and target in x and not any(inc)
    for i in range(n):
        step = x[i+1]-x[i]
        assert step>0
        dh = (H[i+1]-H[i])/step
        def repair(g,z,p):
            nonlocal repaired,clipped
            q = dh*dh/(4*(z-base))
            l = max(g,Q(-(-GRID*q//1),GRID))
            bound = Q(isqrt((l-q)*(1-z/4)*GRID**2//1),GRID)
            v = min(max(p,-bound),bound)
            assert l>=q+v*v/(1-z/4)
            repaired += int(g!=l)
            clipped += int(p!=v)
            return l,v
        l,lp = repair(al[i],H[i],pl[i])
        z,rp = repair(ar[i],H[i+1],pr[i])
        u0,v0 = x[i],x[i+1]
        mid = A+step*l/2
        end = mid+step*z/2
        b1 = B+step*(A-2*lp+inc[i])/3
        b2 = b1+step*(mid-lp-rp+inc[i])/3
        b3 = b2+step*(end-2*rp+inc[i])/3
        cells.append((x[i],step,H[i],H[i+1]-H[i],A,step*l,step*(z-l)/2,B,3*(b1-B),3*(b2-2*b1+B),b3-3*b2+3*b1-B,step*inc[i]))
        def prod(y,t):
            return [A*y,(A*t+2*mid*y)/3,(end*y+2*mid*t)/3,end*t]
        qa,qv = prod(lam*u0-d-a,lam*v0-d-a),prod(u0+d,v0+d)
        for j in range(4 if i==n-1 else 3):
            y = x[i]+step*j/3
            hh = ((3-j)*H[i]+j*H[i+1])/3
            bb = [B,b1,b2,b3][j]
            K = qa[j]+m*y+k+(1+hlow)*hh
            U = bb+u+w*y-hh/2
            V = qv[j]-bb+c-hh/2
            points.append((U,V,K))
            if 'price' in r and (y>=target if target>0 else y<=target):
                points.append((U-shift,V+shift,K))
        A,B = end,b3
    bound = Q(7,20)*(-k-u-a*w-c-(1-a*a)*D)
    return D,bound,base,points,repaired,clipped


def prove(data,eps,cells):
    D,bound,base,pts,repaired,clipped = knots(data,cells)
    pieces = depth = 0
    for i,(u,v,k) in enumerate(pts):
        x,y,t = u*S//1, v*S//1, (k+eps)*S//1
        if t<0:
            raise ValueError((i,t))
        z = isqrt(t*(D*S//1))
        for a,b in [(x,y),(y,x)]:
            try:
                p,h = cone(a,b,z)
            except ValueError as e:
                raise ValueError((i,e.args))
            pieces += p
            depth = max(depth,h)
    rate = bound-Q(7,20)*eps
    return dict(n=data['n'],lam=str(data['lam']),eps=str(eps),repaired=repaired,
               clipped=clipped,points=len(pts),pieces=pieces,depth=depth,rate=str(rate),floor=rate*10**13//1)
