"""Exact checks for the two boundary layers. Python 3.12, SymPy 1.14."""
from pathlib import Path
import json
import sys
import sympy as s

FILE = Path(__file__).with_suffix(".json")
N = 7
counts = {}


def test(key, expr):
    q = s.cancel(s.together(expr))
    assert not q, (key, s.factor(q))
    counts[key] = counts.get(key,0)+1


class Jet:
    """Q(k,t,x,...)[e] / e**N. Coefficients are exact SymPy expressions."""
    def __init__(self, v):
        self.x = ([s.expand(t) for t in v]+[s.S.Zero]*N)[:N]

    @staticmethod
    def wrap(v):
        return v if isinstance(v, Jet) else Jet([v])

    def __add__(self, z):
        return Jet([u+v for u,v in zip(self.x,self.wrap(z).x)])

    __radd__ = __add__

    def __neg__(self):
        return Jet([-v for v in self.x])

    def __sub__(self, z):
        return self+(-z)

    def __rsub__(self, z):
        return -self+z

    def __mul__(self, z):
        u, v = self.x, self.wrap(z).x
        return Jet([sum(u[j]*v[i-j] for j in range(i+1)) for i in range(N)])

    __rmul__ = __mul__

    def inv(self):
        a = self.x[0]
        assert a != 0
        u = [1/a]
        for i in range(1,N):
            u.append(s.expand(-sum(self.x[j]*u[i-j] for j in range(1,i+1))/a))
        return Jet(u)

    def __pow__(self, n):
        assert isinstance(n,int) and n>=0
        if not n:
            return Jet([1])
        return self if n==1 else self*self**(n-1)

    def __truediv__(self, z):
        return self*self.wrap(z).inv()

    def __rtruediv__(self, z):
        return self.inv()*z

    def log(self):
        assert self.x[0]==1
        return sum((-1)**(i+1)*(self-1)**i/i for i in range(1,N))

    def ah(self):
        assert self.x[0]==0
        return sum(self**i/i for i in range(1,N,2))

    def sub(self, x, y):
        return Jet([v.subs(x,y) for v in self.x])

    def down(self, n=1):
        assert self.x[:n]==[0]*n
        return Jet(self.x[n:])

    def check(self,key,degree):
        for v in self.x[:degree+1]:
            test(key, v)


def local():
    x,k,t,y,v = s.symbols("x k tau y v")
    a = Jet([0,1])
    h = 3+t*a
    b = 2*a/(h-2*a)
    c = 1+2*b
    X = 1+b*(1+x)
    Y = b+(k-1)*b**2/c
    j = Y-(2*a/h).ah()
    C = (2*a.ah()-j).down()
    D = C+2/(1-a**2)
    A = -b/X
    ad = h+a*k

    def rem(V):
        return V-(V.sub(x,1)*(1+x)+V.sub(x,-1)*(1-x))/2

    U = rem(X.log()-Y*x)
    V = rem(A.down()*(a*x+ad)-X.log())
    K = D*(1-a**2)+rem(A.down()*((a*k-1)*x*a-a*a-ad))
    Cx = C-(U+V)/2
    jx = j*x-(U-V)/2
    (Cx-2+4*k*a/9).check("inner_C",1)
    (jx-a**2*(4*k*x/9)).check("inner_j",2)
    z = a*x+a**2*(1-x**2)*(s.Rational(1,3)+8*x/(9*k))
    (2*z.ah()-Cx*z-jx).check("inner_stationarity",3)
    p = (2/(1-z**2)+Cx)/D
    (p-1-a**2*5*(x*x-1)/9).check("inner_scale",2)
    cost = K-(2+Cx+(jx-2*z.ah())*z)**2/(1-z**2)/D
    (cost-a**5*(1-x**2)**2*64*(3*t-4*k-4*x*x/k)/729).check("inner_cost",5)
    r, rate = p*(1+z),p*(1-z)
    Q = A.down()*((a*k-1)*x*a-a*a+a*x*rate+ad*(rate-1))-r+rate
    (Q-a**2*(1-x**2)*16/9).check("inner_jump",2)

    def outside(u,z):
        t1, t2 = b*(k+1),b*(k-1)/c
        Co, jo = C+(t1-t2)*u/2-u**2/2,j+(t1+t2)*u/2
        Ko = D*(1-a**2)+(t1*(1+a)-t2*(1-a))*u+(a*k-1)*u**2
        return 2*z.ah()-Co*z-jo, Ko-(2+Co+(jo-2*z.ah())*z)**2/(1-z**2)/D

    eq,value = outside(a*y,a*(1+3*y/2))
    eq.check("constant_extension_root",2)
    (value-a**4*y**3*(33*y+56)/12).check("constant_extension",4)
    eq,value = outside(a*y,a*(1+v))
    (value-4*k*a**3*(v-3*y/2)**2/9).check("shifted_quadratic",3)
    top = s.Poly(value.x[4],y,v)
    test("shifted_quartic",sum(z*y**i*v**j for (i,j),z in top.terms() if i+j==4)
         -(v**4/3+y**2*v**2/2-y**4/16))
    test("tail_minimum",3*y**2/8*(y-2*v/3)**2+v**4/3+y**2*v**2/2-y**4/16
         -(15*y**4-24*y**3*v+32*y**2*v**2+16*v**4)/48)
    amp = -cost.x[5]/Q.x[2]
    test("obstacle",amp-16*(1-x**2)*(k+x**2/k-3*t/4)/81)
    test("endpoint_scale",s.limit(amp.subs({x:1-y*v,t:s.Rational(8,3)-y,k:1})/y**2,y,0)
         -s.Rational(8,27)*v*(1-8*v/3))
    return dict(gap=str(s.factor(cost.x[5])), drift=str(s.factor(Q.x[2])))


def endpoints():
    a,b,k,u,x,r,t,l,C = s.symbols("a b k u x r t ell C")
    c, d = 1+2*b, 2+2/b+k
    H,L = 1+a,1-a
    Y = b+(k-1)*b**2/c
    m = b*(1+b*(1+k)+a*(k+b+b*k))/c
    j = Y-l
    D = C+2/(H*L)
    R = lambda x:(a*k-1)*x-d-a+(x+d)*t
    end = lambda x,A,B:A*R(x)+B*(r-t)-Y*r*x+m*x
    test("endpoint_swap",end(-1,-b,0)-end(1,-b/c,2*l)-2*j*(r-t))
    # G-J uses 2 atanh a = a*C+j.
    # mu(r)=mu(t)=1, mu(rt)=HL, mu(rx)=a. Baseline is 2a*(aC+j+l).
    test("affine_constant",2*a**2*(1/H+1/L)-2*D*a*a
         -Y*a-end(1,-b/c,2*l).subs({r:1,t:1})+2*a*(a*C+j+l))
    for e,y,B0 in [(1,b/c,2*l),(-1,b,0)]:
        xx = e+e*u/y
        A,B = -y+e*u*y,B0+e*u+u*u/2
        change = end(xx,A,B)-end(e,-y,B0)
        R1,T1 = (r,t) if e==1 else (t,r)
        test("constant_patch",change-(-b*(k+1)*(R1-H)+b*(k-1)/c*(T1-L))*u
             -(a*k-1+(r+t)/2)*u**2)
        test("matching",c*((A-Y)*(xx+d)+4)-
             (c*u*u-2*b*(1+b*(k+1))*u-4*b*k-b*b*(k+1)*(k+3)))
        test("join_derivative",s.diff(end(x,-b/(1+b*(1+x)),s.log(1+b*(1+x))),x)
             .subs({x:e,r:1+e*a,t:1-e*a}))
    test("tail",s.diff(end(x,Y-4/(x+d),Y*x),x)-a*(k*d+1)*(b*b/c-4/(x+d)**2))
    q = (-2*b*b/a+2*L*D/H-L**2*D**2/2)/8/a**2
    test("endpoint_hessian",a-2*b*b*(2/L**2)/(4/(H*L)**2-C*C)-
          16*a**3*H*q/(D*L*(4-D*H*L)))


def construction():
    a,z,v,x,u = s.symbols("a s v x u")
    M,w,Z = a+z,1+a*z,1-z*z
    ell = s.Function("ell")(x)
    d = (1-z*x)*ell/Z+2*a*x/(w+M*x)
    dd = d.diff(x)
    grad = 2*M*w/(w*w-M*M)
    curv = 4*M**3*w/(w*w-M*M)**2
    H = a*(grad+curv-v)/4
    B = (1+z)/(Z*(w-M))+a/(w-M)**2
    P = -((z*v+(1+z)*grad)/Z+2*a*w/(w-M)**2-(v/Z+a/(w+M)+a/(w-M)))/2
    test("gradient",P+(dd.subs(ell.diff(x),grad).subs(ell,-v).subs(x,-1)-
         (d.subs(ell,v).subs(x,1)-d.subs(ell,-v).subs(x,-1))/2)/2)
    test("second_cost",B-1/(w-M)**2)
    b = 2*z/(1-z)**2
    D = (v-b)/a+2/(1-a*a)
    Q = (-2*b*b/a+2*(1-a)*D/(1+a)-(1-a)**2*D**2/2)/8/a**2
    test("exact_schur",H-P**2/(4*B)-a**4*((1-z)/(1+z))**2*Q)
    # v=2 atanh(a)+2 atanh(s), s=a*u. Terms of order >=3 drop out.
    R = s.cancel((-P/(2*a**2*B)).subs({z:a*u,v:2*a*(1+u)}))
    test("tuning",R.subs(a,0)-(1+u)**2)
    n,theta = s.symbols("n theta")
    w0 = 3/(8*(2*n+1))
    s1,s2 = n*(n+1)/2,n*(n+1)*(2*n+1)/6
    lin = 2048*theta*w0**2*(3*s1/8-w0*s2)/(729*3)
    qr = 2048*theta**2*w0**3*s2/(243*9)
    test("summation",lin-qr-(2*theta-theta**2)*(1-1/(2*n+1)**2)/486)
    g = 16*(1-x**2)*(u+x**2/u)/81
    E = 3*s.integrate(g.diff(x)**2,(x,z,1))/4
    E0 = 1024*(1-z)**3*(8*z**4+24*z**3+48*z**2+45*z+15)/(229635*(1-2*z**2))
    test("envelope",s.expand(E).subs(u**2,1-2*z*z)-E0)
    poly = 20*z**5+40*z**4+46*z**3+17*z**2-12*z-6
    test("derivative",E0.diff(z)-4096*z*(z-1)**2*poly/(229635*(2*z*z-1)**2))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use default options or --write.")
    endpoints()
    construction()
    summary = local()
    data = dict(output=summary,identities=counts,total=sum(counts.values()))
    if sys.argv[1:]:
        FILE.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(FILE.read_bytes())
    print(data)
