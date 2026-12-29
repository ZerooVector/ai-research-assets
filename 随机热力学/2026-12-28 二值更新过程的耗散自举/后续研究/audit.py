"""Rebuild the two main dual tests. Independent of check.py and activity.py."""
import sys
import json
from pathlib import Path
from fractions import Fraction as Q
from decimal import Decimal as D, localcontext
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"复现"))
from independent import scalar, sqrt_floor, rn

a = Q(19,21)
if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def cellwise(file,base,lam,n,target):
    dat = json.loads((HERE/file).read_bytes(),parse_float=Q)
    assert dat.get("base",0)==base and dat["lam"]==lam and dat["mode"]=="plain"
    x,h,p,l,r = [[rn(q) for q in dat[k]] for k in ("x","H","p","left","right")]
    assert len(p)==n==len(l)==len(r) and len(h)==len(x)==n+1
    u,w,c,m,k,d = [rn(dat["values"][key]) for key in "uwcmkD"]
    k += Q(1,10**6)
    assert d>0
    result = -Q(7,20)*(u+a*w+c+k+d*(1-a*a))
    assert result==target
    f = (3+lam)/a
    x[0],x[-1] = -f,(f+a)/lam
    A = rn(dat["A"][0])
    B = Q(0)
    om = 2-sqrt_floor(1-a*a)-Q(1,10**14)
    assert (2-om)**2>=1-a*a and 0<om<2
    checks = 0
    for i in range(n):
        dx = x[i+1]-x[i]
        assert dx>0
        G = (h[i+1]-h[i])/dx
        T = (r[i]-l[i])/dx
        # Exact cell-specific curvature bounds, ignoring saved A[1:].
        du = dv = dk = 0
        for j,M in ((i,l[i]),(i+1,r[i])):
            assert base<h[j]<4
            assert M>=G**2/(4*(h[j]-base))+p[i]**2/(1-h[j]/4)
            du = max(du,M)
            dv = max(dv,M+T*(x[j]+f))
            dk = max(dk,2*lam*M+T*(lam*x[j]-f-a))
        for j in (i,i+1):
            if j!=i:
                B += dx*(A-2*p[i])+dx**2*l[i]/2+dx**3*T/6
                A += dx*l[i]+dx**2*T/2
            U = B+u+w*x[j]-h[j]/2-du*dx**2/8
            V = (x[j]+f)*A-B+c-h[j]/2-dv*dx**2/8
            K = (lam*x[j]-f-a)*A+m*x[j]+k+om*h[j]-dk*dx**2/8
            assert K>=0
            R = sqrt_floor(K*d)
            checks += scalar(U,V,R)+scalar(V,U,R)
    print(file, result, "Taylor nodes",checks,flush=True)
    return result


if __name__=="__main__":
    cellwise("fine_quad_plain_960_16.json",0,16,960,
             Q(341609334705280721,126000000000000000))
    v = cellwise("split3.65_fine_quad_plain_640_5.json",Q(73,20),5,640,
                 Q(4545604315268809,1680000000000000))
    with localcontext() as ctx:
        ctx.prec = 58
        rate = D(v.numerator)/v.denominator
        h = 1-D(80).sqrt()/21
        A = D("3.69619")
        z = (1-(1-h/A)**2).sqrt()
        cost = rate+D(".35")*D("3.65")*(A*z*((1+z)/(1-z)).ln()/4-h)
        print("Activity test at",A,"cost",cost)
        assert D("2.727406774752")<cost<D("2.727406774753")
