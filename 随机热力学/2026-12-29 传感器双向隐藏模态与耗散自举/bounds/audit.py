"""Independent rational Taylor audit. No imports from the search or certificate checkers."""
import csv
import json
import sys
from pathlib import Path
from fractions import Fraction as Q
from math import isqrt
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
S = 10**14
if not __debug__:
    raise ValueError("Enable assertions.")


def rn(x):
    return Q(round(x*S), S)


def root(x):
    y = Q(isqrt(x.numerator*S*S//x.denominator),S)
    assert y*y <= x < (y+Q(1,S))**2
    return y


@lru_cache(None)
def log_interval(x):
    assert 0 < x <= 1
    if x < Q(1,2):
        u, v = log_interval(Q(1,2))
        a, b = log_interval(2*x)
        return a+u, b+v
    y = (1-x)/(1+x)
    f = -2*sum(y**j/j for j in range(1,64,2))
    return f-2*y**65/(65*(1-y*y)), f


def scalar(u,v,r):
    """Check u+vy^2+2ry-2(1-y^2)log(y) >= 0 by interval Taylor bounds."""
    count = 0
    intervals = [(Q(0), Q(1))]
    while intervals:
        count += 1
        a,b = intervals.pop()
        assert b-a > Q(1, 2**35)
        x = (a+b)/2
        if a==0:
            if u+min(v,0)*b*b-2*(1-b*b)*log_interval(b)[1] >= 0:
                continue
        else:
            ll, lu = log_interval(x)
            h = (b-a)/2
            f = u+v*x*x+2*r*x-2*(1-x*x)*lu
            d = max(abs(2*v*x+2*r+4*x*t+2*x-2/x) for t in (ll,lu))
            # f'' decreases on (0,1].
            curvature = min(0,2*v+4*log_interval(b)[0]+6+2/b**2)
            if f-d*h+curvature*h*h/2 >= 0:
                continue
        intervals += [(a,x),(x,b)]
    return count


def audit(row):
    data = json.loads((ROOT/row["file"]).read_bytes(),parse_float=Q)
    a, g, lam = Q(3,5), Q(data["drive"]), Q(data["lam"])
    assert lam>0 and g>a and data["mode"]=="plain" and not data.get("base",0)
    D = (1+2*g+lam)/a
    x,H,p,l,r = [[rn(q) for q in data[key]] for key in ("x","H","p","left","right")]
    n = len(p)
    assert len(H)==len(x)==n+1 and len(l)==len(r)==n and min(H)>0 and max(H)<4
    u,w,c,m,k,q = [rn(data["values"][key]) for key in "uwcmkD"]
    k += Q(row["eps"])
    remaining = -u-a*w-c-k-(1-a*a)*q
    assert q>0 and remaining == Q(row["bound"])
    x[0], x[-1] = -D, (D+a)/lam
    A,B = rn(data["A"][0]), Q(0)
    rho = 1+g-root(g*g-a*a)-Q(1,S)
    assert 0<rho<1+g and (1+g-rho)**2>=g*g-a*a
    boxes = count = 0
    for i in range(n):
        length = x[i+1]-x[i]
        assert length>0
        z = (H[i+1]-H[i])**2/(4*length**2)
        slopes = [max(v,Q(-((-S*z/H[i+j])//1),S)) for j,v in enumerate([l[i],r[i]])]
        e = min(root((slopes[j]-z/H[i+j])*(1-H[i+j]/4)) for j in (0,1))
        phi = min(max(-e,p[i]),e)
        count += int(p[i]!=phi)
        alpha,beta = slopes[0], (slopes[1]-slopes[0])/length
        # Get second derivatives directly from local polynomial coefficients.
        U0 = B+u+w*x[i]-H[i]/2
        U1 = A-2*phi+w-(H[i+1]-H[i])/(2*length)
        U2,U3 = alpha/2,beta/6
        V0 = A*(x[i]+D)-B+c-H[i]/2
        V1 = alpha*(x[i]+D)+2*phi-(H[i+1]-H[i])/(2*length)
        V2,V3 = (alpha+beta*(x[i]+D))/2,beta/3
        K0 = A*(lam*x[i]-D-a)+m*x[i]+k+rho*H[i]
        K1 = alpha*(lam*x[i]-D-a)+lam*A+m+rho*(H[i+1]-H[i])/length
        K2,K3 = lam*alpha+beta*(lam*x[i]-D-a)/2,lam*beta/2
        def lower(t,f0,f1,f2,f3):
            defect = length**2*max(0,2*f2,2*f2+6*f3*length)/8
            return f0+t*(f1+t*(f2+t*f3))-defect
        for j,t in enumerate((Q(0),length)):
            assert slopes[j]>=z/H[i+j]+phi**2/(1-H[i+j]/4)
            U = lower(t,U0,U1,U2,U3)
            V = lower(t,V0,V1,V2,V3)
            K = lower(t,K0,K1,K2,K3)
            assert K>=0
            R = 2*root(K*q)
            boxes += scalar(2*U,2*V,R)+scalar(2*V,2*U,R)
        A += length*(alpha+beta*length/2)
        B += length*(U1-w+(H[i+1]-H[i])/(2*length)+length*(U2+length*U3))
    return dict(file=row["file"],bound=str(remaining),adjusted=count,taylor_boxes=boxes)


if __name__ == "__main__":
    with (ROOT/'certified.csv').open(encoding='utf8') as f:
        rows = [row for row in csv.DictReader(f) if '_plain_640_12' in row['file']]
    assert len(rows)==6
    results = []
    for row in rows:
        result = audit(row)
        print(result,flush=True)
        results.append(result)
    path = ROOT/'audit.json'
    text = json.dumps(results,indent=2)+'\n'
    if '--write' in sys.argv:
        path.write_text(text,encoding="utf8",newline='\n')
    assert text==path.read_text(encoding="utf8")
