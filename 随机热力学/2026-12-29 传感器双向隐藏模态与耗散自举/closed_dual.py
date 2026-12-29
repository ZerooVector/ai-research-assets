"""Rational, all-position lower bounds in the common two-dimensional closure class."""
import json
from fractions import Fraction as Q
from math import isqrt, asinh, sinh, cosh, tanh
from verify import ROOT, emit

S = 10**21
s = Q(4,5)
z = s*s
a = Q(3,5)


def lb(v):
    return Q((v*S)//1, S)


def ub(v):
    return -lb(-v)


def log_range(x):
    """Fixed-point enclosure of log of a rational; always returns multiples of 1/S."""
    assert x>0
    if x<1:
        l,u = log_range(1/x)
        return -u,-l
    k = x.numerator.bit_length()-x.denominator.bit_length()
    if x < 2**k:
        k -= 1
    x /= 2**k
    assert 1<=x<=2
    y = (x-1)/(x+1)
    # Exact floor of each positive term after downward fixed-point multiplications.
    t = v = (y*S)//1
    lo = 0
    for i in range(1,52,2):
        lo += 2*t//i
        t = (t*v//S)*v//S
    # Each of at most 51 factors contributes at most 1 unit, plus rounding.
    # The omitted tail from power 53 is below 1 unit.
    assert 2*S*9 < 8*53*3**53
    if k:
        l,u = LOG2
        return Q(lo,S)+k*l, Q(lo+6000,S)+k*u
    return Q(lo,S),Q(lo+6000,S)


LOG2 = (Q(693147180559945309417,S),Q(693147180559945309418,S))
# Prove the adopted log(2) bracket independently.
q = sum(2*Q(1,3)**i/i for i in range(1,62,2))
assert LOG2[0]<q<q+Q(9,4*63*3**63)<LOG2[1]


class Field:
    """W,L interval anchors for a succession of reciprocal or constant profiles."""
    def __init__(self, points, poles):
        self.x = points
        self.poles = poles
        assert len(points) == 1+len(poles)
        self.vals = [(Q(0),)*4]
        for i, k in enumerate(poles):
            assert 0 < points[i] < points[i+1] < k
            self.vals.append(self.at(i, points[i+1]))

    def at(self, i, x):
        # i=-1 and i=len(poles) are the constant exterior continuations.
        ext = i<0 or i>=len(self.poles)
        j = max(0,i)
        v = self.x[j]
        l,h,m,n = self.vals[j]
        k = self.poles[max(0,min(i,len(self.poles)-1))]
        diff = x-v
        theta = 1/(k-v)
        if ext:
            dw = theta**2*diff
            al = au = theta*diff-dw*diff/2
        else:
            dw = 1/(k-x)-theta
            al,au = log_range((k-v)/(k-x))
        z0,z1 = (theta-l)*diff,(theta-h)*diff
        return lb(l+dw),ub(h+dw),lb(m+al+min(z0,z1)),ub(n+au+max(z0,z1))

    def size(self,i,l,r):
        ext = i<0 or i>=len(self.poles)
        k = self.poles[max(0,min(i,len(self.poles)-1))]
        theta = 1/(k-(self.x[max(0,i)] if ext else r))
        assert theta>0
        b = max(abs(self.at(i,l)[0]),abs(self.at(i,r)[1]))
        return ub(theta),ub(b)


def contact(P,Q0):
    """Uniform over the visible asymmetry via E''>=4, including nonzero slope."""
    b = float(Q0-P)/2
    w = asinh(b)/2
    for _ in range(8):
        w -= (2*w+sinh(2*w)-b)/(2+2*cosh(2*w))
    t = Q(round(tanh(w)*10**12),10**12)
    assert -1<t<1
    lo,hi = log_range((1+t)/(1-t))
    f = min(lo*t,hi*t)+(P+Q0+(P-Q0)*t)/2
    d0 = 2*t/(1-t*t)+(P-Q0)/2
    return lb(f-max(abs(lo+d0),abs(hi+d0))**2/8)


def prove(rec, target):
    g = rec['g']
    h = 1+g
    c = 2*h-z
    nu = rec["nu"]
    U = rec["x"]
    assert s < U[0]
    points = [z/x for x in U[::-1]]+U
    n = len(U)
    F = Field(points, rec["K"])
    right = h+Q(isqrt((g*g-a*a)*S*S//1)+1,S)
    assert (right-h)**2>g*g-a*a and right>U[-1]
    # The field can overrun the spectral domain by one rounding unit.
    def value(i,j,x):
        y = z/x
        r,t,l,u = F.at(i,x)
        b,d,e,f = F.at(j,y)
        m = (x-h)**2-(g*g-a*a)
        k = (y-h)**2-(g*g-a*a)
        P = lb((min(r*m,t*m)-nu)/x+l-f)
        Q0 = lb((min(b*k,d*k)-nu)/y+e-u)
        return contact(P,Q0)+nu

    def curvature(i,j,l,r):
        # Bounds in the speed variable. First and second derivatives of W and L.
        y0,y1 = z/r,z/l
        t,W = F.size(i,l,r)
        u,Z = F.size(j,y0,y1)
        dy = y1/l
        ddy = 2*y1/l**2
        def full(A,B,t,W):
            p0,p1 = A-2*h+c/A,B-2*h+c/B
            p = max(abs(p0),abs(p1),2*h)
            d = 1+c/A**2
            first = d*W+p*t*t+abs(nu)/A**2+2*t+W
            second = 2*(c*W+abs(nu))/A**3+(2*d+2*p*t+1)*t*t
            return first,second
        # For the constant tail |L''|=theta^2 too.
        A,B = full(l,r,t,W)
        C,D = full(y0,y1,u,Z)
        return ub(max(B+u*u*dy*dy+(2*u+Z)*ddy, D*dy*dy+C*ddy+t*t))

    count = depth = 0
    smallest = Q(10**8)
    for idx,(l,r) in enumerate(zip([s]+U,U+[right])):
        i,j = n-1+idx,n-1-idx
        a0,b0 = value(i,j,l),value(i,j,r)
        maxcurv = curvature(i,j,l,r)
        queue = [(l,r,a0,b0,0,maxcurv)]
        while queue:
            L,R,p,q,d,m = queue.pop()
            assert min(p,q)>target, (g,'target failed', float(L),float(R),float(min(p,q)),float(target))
            margin = min(p,q)-target-(R-L)**2*m/8
            if margin>=0:
                count += 1
                depth = max(depth,d)
                smallest = min(smallest,margin)
            else:
                assert d<38
                x = (L+R)/2
                test = value(i,j,x)
                for l0,r0,v0,w0 in ((L,x,p,test),(x,R,test,q)):
                    mm = curvature(i,j,l0,r0) if d in (2,5,9) else m
                    queue.append((l0,r0,v0,w0,d+1,mm))
    return dict(g=str(g), n=rec["n"], lower=str(target), boxes=count,depth=depth,
                slack=str(lb(smallest)))


if __name__ == "__main__":
    records = json.loads((ROOT/"closed_inputs.json").read_bytes(),parse_float=Q)
    targets = ["1.167539642","1.33850572","1.6450269","1.91939"]
    rows = []
    for rec, goal in zip(records,targets):
        v = prove(rec,Q(goal))
        print(v,flush=True)
        rows.append(v)
    emit("closed_lower.json", rows)
