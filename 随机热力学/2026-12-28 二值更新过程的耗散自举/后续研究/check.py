"""Check mixed-moment and single-coordinate certificates, with rational arithmetic."""
import csv
import hashlib
import io
import json
import sys
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'复现'))
from verify import neglog, rounded, sqrt_down, S

if not __debug__:
    raise RuntimeError("Do not disable assertions.")


@lru_cache(None)
def tangent(i, q):
    at = Q(2*i+1,2*q)
    return (2*S + int(2*S*neglog(at)), (-4*q*S)//(2*i+1), (4*q*S)//(2*i+1))


def cone(u,v,r):
    pending = [(0,1)]
    leaves = depth = 0
    while pending:
        i,q = pending.pop()
        t,b,d = tangent(i,q)
        a,b,c = u+t, b+2*r, v-t
        j = i+1
        l = ((d*i+c*q)*i+b*q*q)*i+a*q**3
        h = ((d*j+c*q)*j+b*q*q)*j+a*q**3
        if min(l,h,3*l+(3*d*i+2*c*q)*i+b*q*q,
               3*h-(3*d*j+2*c*q)*j-b*q*q) >= 0:
            leaves += 1
            depth = max(depth, q.bit_length()-1)
        elif q>=2**26:
            raise ValueError(("cone",i,q,u,v,r))
        else:
            pending.extend([(2*i,2*q),(2*i+1,2*q)])
    return leaves, depth


def knots(data):
    a, lam, n = Q(19,21), Q(data["lam"]), data["n"]
    assert lam>0
    d = (3+lam)/a
    omega = 2-sqrt_down(1-a*a)-Q(1,S)
    assert 0<omega<2 and (2-omega)**2>=1-a*a
    x,A,H,p = [[rounded(v) for v in data[key]] for key in ('x','A','H','p')]
    x[0],x[-1] = -d,(d+a)/lam
    assert len(x)==len(H)==len(A)==len(p)+1==n+1 and 0<min(H)<=max(H)<4
    B = [Q(0)]
    du,dv,dk = ([Q(0)]*(n+1) for _ in range(3))
    quad = "left" in data
    base = Q(data.get("base",0))
    assert 0<=base<min(H)
    clip = repair = 0
    for i,trial in enumerate(p):
        dx = x[i+1]-x[i]
        assert dx>0
        slope = (A[i+1]-A[i])/dx
        g = (H[i+1]-H[i])/dx
        if quad:
            l,r = [rounded(data[k][i]) for k in ('left','right')]
        else:
            l = r = slope
        # Round both endpoint derivatives up if needed. Integrate from the previous A.
        z = g*g/(4*(H[i]-base))
        w = g*g/(4*(H[i+1]-base))
        if not quad:
            z = w = max(z,w)
        repair += int(l<z or r<w)
        l = max(l,-((-z*S)//1)*Q(1,S))
        r = max(r,-((-w*S)//1)*Q(1,S))
        cap = min((l-z)*(1-H[i]/4),(r-w)*(1-H[i+1]/4))
        phi = min(sqrt_down(cap),max(-sqrt_down(cap),trial))
        clip += int(phi!=trial)
        for j,m in [(i,l),(i+1,r)]:
            assert m >= g*g/(4*(H[j]-base))+phi**2/(1-H[j]/4)
            for loss, second in [(du,m),(dv,m+(x[j]+d)*(r-l)/dx),
                                 (dk,2*lam*m+(lam*x[j]-d-a)*(r-l)/dx)]:
                gap = max(0,second)*dx*dx/8
                for h in [i,i+1]:
                    loss[h] = max(loss[h],gap)
        B.append(B[-1]+dx*(A[i]-2*phi+dx*(2*l+r)/6))
        A[i+1] = A[i]+dx*(l+r)/2
    return a,lam,d,omega,x,A,B,H,du,dv,dk,clip,repair


def check(path,eps):
    raw = path.read_bytes().replace(b'\r\n',b'\n')
    data = json.loads(raw.decode('utf8'),parse_float=Q)
    a,lam,d,om,x,A,B,H,du,dv,dk,clips,repairs = knots(data)
    mode = data["mode"]
    u,w,c,m,k,D,L = [rounded(data["values"][key]) for key in "uwcmkDL"]
    assert mode in ("plain","pair","moment") and D>0
    if mode=="plain":
        L = Q(0)
    if mode=="moment":
        assert L>=0
    k += eps
    def down(q):
        return (q*S)//1
    U,V,K = [],[],[]
    for i,y in enumerate(x):
        U.append(down(B[i]+u+w*y-H[i]/2-du[i]))
        V.append(down(A[i]*(y+d)-B[i]+c-H[i]/2-dv[i]))
        K.append(down(A[i]*(lam*y-d-a)+m*y+k+om*H[i]-dk[i]))
    leaves = depth = count = 0
    for i,xi in enumerate(x):
        for j in (range(i,len(x)) if mode=="pair" else [i]):
            if mode=="pair":
                uu,vv = (U[i]+V[j])//2,(V[i]+U[j])//2
                kk = (K[i]+K[j])//2+down(L*xi*x[j])
            else:
                uu,vv,kk = U[i],V[i],K[i]+down(-L*xi*xi)
            if kk<0:
                raise ValueError(("K",i,j,kk))
            R = isqrt(kk*down(D))
            count += 1
            try:
                for l,r in ((uu,vv),(vv,uu)):
                    hits,dep = cone(l,r,R)
                    leaves += hits
                    depth = max(dep,depth)
            except ValueError as exc:
                raise ValueError((i,j,exc.args))
    b = Q(7,20)*(-k-u-c-w*a-D*(1-a*a)+L)
    return dict(file=path.name,eps=str(eps),base=str(data.get("base",0)),clipped_p=clips,repaired=repairs,vertices=count,
                boxes=leaves,depth=depth,bound=str(b),floor_12=int(b*10**12),
                sha256=hashlib.sha256(raw).hexdigest())


def main():
    buf = io.StringIO()
    for i,path in enumerate(sorted(HERE.glob("*_*_*.json"))):
        eps = Q(3 if path.name=="quad_pair_320_17.json" else 1,10**6)
        res = check(path,eps)
        print(path.name,res["floor_12"],res["boxes"],flush=True)
        if i==0:
            writer = csv.DictWriter(buf,fieldnames=list(res),lineterminator="\n")
            writer.writeheader()
        writer.writerow(res)
    out = HERE/"certified.csv"
    if "--write" in sys.argv:
        out.write_text(buf.getvalue(),encoding="utf8",newline="\n")
    assert buf.getvalue() and buf.getvalue()==out.read_text(encoding="utf8")


if __name__=="__main__":
    main()
