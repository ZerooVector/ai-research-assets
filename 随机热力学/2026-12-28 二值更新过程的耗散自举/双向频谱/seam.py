"""Exact local expansions and sign checks. CPython 3.12, SymPy 1.14."""
from pathlib import Path
import json
import sys
import sympy as s

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"双端临界律"))
from algebra import Jet, test, counts


def endpoints():
    a=Jet([0,1])
    b=2*a/(3-2*a)
    j=b-(2*a/3).ah()
    C=(2*a.ah()-j).down()
    D=C+2/(1-a**2)
    l,q,w=s.symbols("l s w")
    ans={}
    for side in (-1,1):
        x,v=side*(1+l),side*(1+q)
        y=2*a/(3+side*2*a)
        u=y*l
        Co=C+b*u-u**2/2
        jo=j+b*u
        Ko=D*(1-a**2)+2*b*(1+a)*u+(a-1)*u**2
        z=a*(1+l)+w*a**2
        eq=2*z.ah()-Co*z-jo
        eq.check("outer_z",2)
        test("implicit_derivative",s.diff(eq.x[3],w)-s.Rational(4,9))
        # w is arbitrary, so the checks also apply to its true optimal value.
        p=(2/(1-z**2)+Co)/D
        (p-1-a**2*(10*l+4*l*l)/9).check("outer_scale",2)
        cost=Ko-(2+Co+(jo-2*z.ah())*z)**2/(1-z**2)/D
        (cost-a**4*(112*l**3+44*l**4)/81).check("outer_cost",4)
        z=side*z
        r,t=p*(1+z),p*(1-z)
        R=(a-1+t)*x-a+(3+a)*(t-1).down()
        B=-R+(v-x)*(r-t)
        T=y*B-r+t
        delta=y-2*a/(3+2*a*v)
        (side*B-3*(1+l)).check("B",0)
        (T-a**2*(-14*l*l+12*l*q-32*l+12*q)/9).check("T",2)
        (side*delta-4*a**2*q/9).check("delta",2)
        change=side*(delta**2*B-2*delta*T)
        (change-a**4*16*q*(7*l*l-3*l*q+16*l-3*q)/81).check("kernel",4)
        integ=s.integrate(change.x[4],(q,0,l))
        test("spare_cost",cost.x[4]-integ-4*l**4/81)
        # q in [0,l]. Certify sign by positive coefficients in (q,l-q).
        g=s.Symbol("gap")
        for name,expr in [("minus_T",-T.x[2]),("kernel",change.x[4])]:
            poly=s.Poly(expr.subs(l,q+g),q,g)
            assert all(z>0 for z in poly.coeffs())
            counts[name+"_nonnegative"]=counts.get(name+"_nonnegative",0)+1
        ans[str(side)] = dict(scale=str(s.factor(p.x[2])), B=str(s.factor(side*B.x[0])),
                  T=str(s.factor(T.x[2])), kernel=str(s.factor(change.x[4])),
                  paid=str(s.factor(integ)), cost=str(s.factor(cost.x[4])),
                  spare=str(s.factor(cost.x[4]-integ)))
    assert ans["1"]==ans["-1"]
    return ans


def edge_terms():
    x,a,z,P,N,r,t,f,g,c,u,h=s.symbols("x a z P N r t f g c u h")
    I=P-N
    W=P*h-I*z
    psi=s.Function("psi")(z)
    T=I-psi*W
    F=f+(g-f)*z/h
    test("edge_sign",s.diff(F*T,z)-
         (F.diff(z)+psi*F)*T-(psi**2-psi.diff(z))*W*F)
    test("gradient",s.integrate(W*F.diff(z)**2,(z,0,h))-(P+N)*(g-f)**2/2)
    b=2*a/(3-2*a)
    d=3/a+1
    for side in (-1,1):
        y=2*a/(3+side*2*a)
        v=side*(1+u/y)
        delta=side*(-2/(v+d)+y)
        known=y*u/(2+u) if side==1 else y*(u-2*b)/(2+2*b-u)
        test("outer_jump",delta-known)
    L=(a-1+t)*x-a-d*(1-t)-c
    test("truncated_cut",-L+(z-x)*(r-t)-(-(a-1+r)*x+a+d*(1-t)+z*(r-t)+c))
    q=s.Function("q")(x)
    v=s.Function("v")(x)
    raw=(q+x*v).diff(x)**2-v.diff(x)**2
    target=s.diff(q,x)**2+2*(x*q.diff(x)-q)*v.diff(x)-(1-x**2)*v.diff(x)**2
    test("harmonic_pullback",raw-target-s.diff(x*v**2+2*q*v,x))


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use no options or --write.")
    edge_terms()
    data=dict(expansions=endpoints(),checks=counts,total=sum(counts.values()))
    p=ROOT/"seam.json"
    if sys.argv[1:]:
        p.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(p.read_bytes())
    print(data["total"],"symbolic checks")
