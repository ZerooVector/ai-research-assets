"""Independent rational Bernstein checks against the full rate cone."""
from pathlib import Path
import sys
import json
from fractions import Fraction as Q
from math import isqrt
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'后续研究'))
from check import cone,S
from activity import phi,h as hlow

HIGH = Q("2.711282173885")
GRID = 10**18


def cut(v):
    return Q(round(v*GRID),GRID)


def knots(r):
    a = Q(19,21)
    lam,base = Q(r['lam']),Q(r.get('base',0))
    d = (3+lam)/a
    assert 0<=base<4 and lam>0
    x,H,al,ar,pl,pr = [[cut(v) for v in r[name]] for name in ('x','H','al','ar','pl','pr')]
    n = r['n']
    assert n+1==len(x)==len(H) and min(H)>base and max(H)<4
    assert all(len(y)==n for y in (al,ar,pl,pr))
    x[0],x[-1] = -d,(d+a)/lam
    u,w,c,m,k,D = [cut(r['values'][name]) for name in 'uwcmkD']
    A,B = cut(r['A0']),cut(r['B0'])
    assert D>0
    repaired = clipped = 0
    points = []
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
        b1 = B+step*(A-2*lp)/3
        b2 = b1+step*(mid-lp-rp)/3
        b3 = b2+step*(end-2*rp)/3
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
        A,B = end,b3
    bound = Q(7,20)*(-k-u-a*w-c-(1-a*a)*D)
    return D,bound,base,points,repaired,clipped


def prove(data,eps):
    D,bound,base,pts,repaired,clipped = knots(data)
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
    def gain(M):
        return Q(7,20)*base*(M*phi(hlow/M)/4-hlow)
    out = dict(n=data['n'],lam=str(data['lam']),base=str(base),eps=str(eps),repaired=repaired,
               clipped=clipped,points=len(pts),pieces=pieces,depth=depth,rate=str(rate),floor=rate*10**13//1)
    if base:
        l,r = 10000,1000000
        while r-l>1:
            x = (l+r)//2
            if rate+gain(Q(x,10000))>HIGH:
                l = x
            else:
                r = x
        M = Q(l,10000)
        assert rate+gain(M)>HIGH
        out.update(jumps=str(M),limit=str((M+1)*21/40),
                   floor_at_cap=(rate+gain(M))*10**13//1)
    return out


def read(f):
    return json.loads(Path(f).read_bytes(),parse_float=Q)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Do not use -O")
    for f in sys.argv[1:]:
        data=read(f)
        for e in [Q(t,10**8) for t in (5,10,20,30,50,80,100,200,500,1000,2000,5000)]:
            try:
                print(f,prove(data,e),flush=True)
                break
            except ValueError as x:
                err=x
        else:
            print("Rejected",f,str(err),flush=True)
