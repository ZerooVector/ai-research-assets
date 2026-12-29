"""Independent Fraction reconstruction of the non-symmetric family."""
import json
from math import factorial
from verify import F, col, trans, prod, inv, mm, mv, diag, emit, ROOT, verify, pretty, log_bounds


s = F(4,5)
d = F(3,5)


def trig(t):
    # No angle is imposed by data. These two rational contrast coefficients
    # are defined via a polynomial, rounded to 18 decimal digits.
    w = [(-1)**(i//2)*t**i/factorial(i) for i in range(90)]
    return [F(round(sum(w[j::2])*10**18),10**18) for j in (0,1)]


def masses(c,f,g):
    a = prod(c[:2],[f,1-f])
    b = prod(c[2:],[g,1-g])
    z = (b-1)/(b-a)
    return [f*z,(1-f)*z,g*(1-z),(1-g)*(1-z)]


def rawblock(x,p,r,n,g,u):
    A = (n[0]-n[1])/2
    B = (n[2]-n[3])/2
    q = [B,-B,-A,A]
    delta,k,l,j,t = u
    z = [-l*a+j*b+t*(c-1) for a,b,c in zip(q,n,x)]
    bias = prod(p,z)+prod(r,q)
    h = 1+g
    mat = trans([[-a for a in x],[2*h*(1-a)-s*s+delta*b for a,b in zip(x,n)],
                 [-k*a for a in n],[v-bias for v in z]])
    return mm(mat,inv(trans([col(4),x,n,q])))


def model(u,g,cs=None):
    x = u[:4]
    y = [s*s/a for a in x]
    p = masses(x,*u[4:6])
    q = masses(y,*u[6:8])
    v = [a*s/b for a,b in zip(q,x)]
    a,b = trig(u[8]) if cs is None else cs
    t = [a,-a,b,-b]
    A = [[sum(w[:2]),sum(w[2:])] for w in (p,v)]
    bias = mv(inv(A),[prod(w,t) for w in (p,v)])
    n = [a-bias[i//2] for i,a in enumerate(t)]
    z = [a*s/b for a,b in zip(n,x)]
    out1,out2 = [[a*b for a,b in zip(c,w)] for c,w in [(x,p),(y,q)]]
    assert sum(p)==sum(q)==sum(out1)==sum(out2)==1
    assert prod(p,n)==prod(q,z)==prod(out1,z)==prod(out2,n)==0
    T = [rawblock(x,p,out2,n,g,u[9:14]),rawblock(y,q,out1,z,g,u[14:19])]
    return T,[diag(x),diag(y)],[p,q]


def checkcase(u,g,cs=None):
    T,M,w = model(u,g,cs)
    values = [m for p in w for m in p]
    for s in range(2):
        values.extend(w[s][i]*T[s][i][j] for i in range(4) for j in range(4) if i!=j)
        values.extend(w[s][i]*M[s][i][i] for i in range(4))
    margin = min(values)
    if margin<=0:
        return dict(feasible=False,min_weight=pretty(margin,margin))
    return dict(feasible=True,min_weight=pretty(margin,margin),**verify(T,M,w,d,g))


def readprobe():
    rows = json.loads((ROOT/"asymmetric.json").read_bytes(),parse_float=F)
    tests = []
    for i,row in enumerate(rows):
        out = checkcase(row["candidate"],row["g"])
        if out["feasible"]:
            assert abs(F(out["sigma"][0])-row["cost"])<F(1,10**8)
        tests.append(dict(index=i,g=row["g"],**{k:v for k,v in out.items() if k!="g"}))
    return tests


if __name__=="__main__":
    tests = readprobe()
    print(len(tests),sum(t["feasible"] for t in tests))
    print([(t["index"],t["U_minus_sigma"]) for t in tests if t["feasible"] and F(t["U_minus_sigma"][0])>0])
    emit("asym_check.json",tests)
