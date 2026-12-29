"""One-sided arithmetic for the activity example. CPython standard library."""
from decimal import Decimal, localcontext, Inexact
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import json
import sys


ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT.parent/"2026-12-27 开放问题与几何随机化"/"16 活动受限时的最优时间判别"
S = 10**25
W = 10**19
if not __debug__:
    raise RuntimeError("Please enable assertions.")


def ceil(x):
    return -((-x)//1)


def shown(low,high,digits=14):
    def fmt(n):
        return ("-" if n<0 else "")+str(abs(n)//10**digits)+"."+str(abs(n)%10**digits).zfill(digits)
    assert low<=high
    return [fmt((low*10**digits)//1),fmt(ceil(high*10**digits))]


def emit(name,data):
    buf = json.dumps(data,ensure_ascii=False,default=str,indent=2)+"\n"
    f = ROOT/name
    if "--write" in sys.argv:
        f.write_text(buf,encoding="utf8",newline="\n")
    else:
        assert f.read_text(encoding="utf8")==buf,name
    print(name,len(buf.encode("utf8")),"bytes OK",flush=True)


@lru_cache(512)
def exp_range(x):
    # Exact positive Taylor series up to degree 110 and geometric bound on tail.
    x = F(x)
    if x<0:
        a,b = exp_range(-x)
        return S*S//b, ceil(F(S*S,a))
    assert x<=20
    a = F(1)
    p = F(1)
    for k in range(1,111):
        a = a*x/k
        p += a
    r = a*x/(111-x)
    return (p*S)//1,ceil((p+r)*S)


def grid(n,limit):
    """Returns exp(-1/n) interval and tanh/sech brackets at j/n."""
    a,b = exp_range(F(-1,n))
    l = r = S
    u,s = [],[]
    for j in range(limit+1):
        assert 0<l<=r<=S
        u.append((S*(S*S-r*r)//(S*S+r*r),(S*(S*S-l*l)+S*S+l*l-1)//(S*S+l*l)))
        s.append((2*S*S*l//(S*S+l*l),(2*S*S*r+S*S+r*r-1)//(S*S+r*r)))
        l,r = l*a//S,(r*b+S-1)//S
    return (a,b),u,s


def packed(x,digits):
    assert min(x)>=0 and max(x)<10**digits
    return Decimal("".join(str(v).zfill(digits) for v in reversed(x)))


def multiply(x,y,digits):
    # x and y have nonnegative coefficients and their product has
    # coefficient sum strictly below 10**digits.
    with localcontext() as ctx:
        ctx.prec = ctx.Emax = 35_000_000
        ctx.traps[Inexact] = True
        z = str(x*y)
    assert "E" not in z and "." not in z
    z = z.zfill((len(z)+digits-1)//digits*digits)
    return [int(z[i:i+digits]) for i in range(len(z)-digits,-1,-digits)]


def overlap(x,n,atoms,cut,variation_limit=0):
    """Evaluate an actual grid distribution and its supporting line.
    atoms is [(positive integer lattice index, integer weight)], sum of weights W.
    Output bounds include the measured loss of mass from every downward rounding.
    """
    assert isinstance(x,F) and x>0 and cut>0
    assert sum(w for i,w in atoms)==W and min(w for i,w in atoms)>0
    k = max(i for i,w in atoms)
    assert min(i for i,w in atoms)>0 and k>=n
    step,u,s = grid(n,max(k,variation_limit))
    d = 2*len(str(S))+2
    kernel = [0]*(2*k+1)
    for i,w in atoms:
        kernel[k+i] += w*s[i][0]//(2*W)
        kernel[k-i] += w*s[i][0]//(2*W)
    assert sum(kernel)<=S
    K = packed(kernel,d)
    block = [exp_range(-x)[0]]
    target = cut*k
    mass = [0]*(2*target+1)
    count = 0
    for j in range(cut+1):
        offset = target-j*k
        assert block==block[::-1] and len(block)==2*j*k+1
        for i,v in enumerate(block):
            mass[offset+i] += v
        if j==cut:
            break
        assert sum(block)<=S and S*S<10**d and d==54
        tmp = multiply(packed(block,d),K,d)
        block = [v*x.numerator//(S*(j+1)*x.denominator) for v in tmp]
        block.extend([0]*(2*(j+1)*k+1-len(block)))
        count += 1
    sbar = F(sum(w*s[i][1] for i,w in atoms),W*S)
    max_mass = exp_range(x*(sbar-1))[1]
    error = max_mass-sum(mass)
    assert 0<=error and sum(mass)>0
    a,b = step
    def prop(y):
        return y*a//S
    q = mass[target:]
    left = 0
    for v in reversed(q):
        left = v+prop(left)
    B = 2*left-q[0]
    # For the kernel summation and the final multiplication by sech.
    err = error+4*(2*target+3)*(1+(b-a))+max(r-l for l,r in s)+3
    D = []
    if variation_limit:
        assert variation_limit<target
        back = [0]*(variation_limit+1)
        y = 0
        for i in range(target,0,-1):
            y = q[i]+prop(y)
            if i<=variation_limit:
                back[i]=y
        now = left
        D.append(B)
        for i in range(1,variation_limit+1):
            D.append((prop(now)+back[i])*s[i][0]//S)
            now = q[i]+prop(now)
    data = dict(mass_loss_upper=error,kernel_error_upper=err-error,
                products=count,B=shown(F(B,S),F(B+err,S),17))
    return B,err,D,u,sbar,data


def h(n,i,u):
    return tuple(F(2*i*c,n*S) for c in u[i])


def correct(x,n,atoms,cut):
    """Repair the exact h-moment with two endpoint atoms. Output is feasible."""
    B,err,D,u,sbar,data = overlap(x,n,atoms,cut)
    m0,m1 = h(n,n,u)
    l,r = atoms[0][0],atoms[-1][0]
    assert l<=n<=r
    if l==r:
        delta = 0
        assert l==n
    else:
        # Actual weight transferred from l to r is (m-Eh)/(h(r)-h(l)).
        residual = [m0-sum(F(w,W)*h(n,i,u)[1] for i,w in atoms),
                    m1-sum(F(w,W)*h(n,i,u)[0] for i,w in atoms)]
        denom = h(n,r,u)[0]-h(n,l,u)[1]
        assert denom>0
        delta = max(map(abs,residual))/denom
        assert delta<F(min(atoms[0][1],atoms[-1][1]),W)
    margin = 2*x*delta
    lo,hi = F(B,S)-margin,F(B+err,S)+margin
    assert margin<F(1,10**13)
    return dict(**data,transfer_abs_le=shown(F(0),delta,21)[1],
                error_probability=shown(lo/2,hi/2,16))
