"""Supporting planes, using rational test slopes to exclude all counting weights."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from count_tilt import I, pos, view, r, z, x0, d, atanh

if not __debug__:
    raise ValueError("do not disable assertions")


def supporting(g0, q0, n0, k, frac):
    g=I(F(g0))
    h=1+g
    W=g**2-z
    X=(x0+atanh(d/g))/d
    q,n=I(F(q0)),I(F(n0))
    H=g**2+z+2*g*z
    P=(g+q)/W
    J=h*P-1+n*r
    D=1+r*(X-P-n)
    Y=z*J+r*(g*P-1+n*(g-z))
    A=z*J**2/D
    Rm=q-n*H-A
    Rp=q+n*H-Y**2/(2-D)
    B=Rp-A/(k-1)
    # Necessary quadratic tests. Insert a mass slope -u at m_minus and
    # a product slope v at m_plus, with 2w=t times m_plus.
    u=J*d/D
    t=Y/(2-D)
    v=u/(k-1)
    weight=I(F(frac))
    def plane(x,y):
        P=(g+x)/W
        J=h*P-1+y*r
        D=1+r*(X-P-y)
        Y=z*J+r*(g*P-1+y*(g-z))
        C1=x-y*H-2*J*d*u+D*u**2
        C2=x+y*H-2*Y*t+(2-D)*t**2-2*J*d*v+D*(k-1)*v**2
        return weight*C1+(1-weight)*C2
    pos(weight,1-weight,2-D,D)
    intercept=plane(I(0),I(0))
    cx=plane(I(1),I(0))-intercept
    cy=plane(I(0),I(1))-intercept
    # q > -1, n >= 0. Both slopes are strictly negative, no finite ceiling on q is used.
    domain=intercept-cx
    pos(-cx,-cy,-domain-I(F(".00084886")))
    return dict(g=g0,q=q0,n=n0,order=k,weight=frac,
                slopes=[view(x,17) for x in (u,t,v)],Rminus=view(Rm),Rplus=view(Rp),
                adjusted=view(B),intercept=view(intercept),q_slope=view(cx),n_slope=view(cy),
                upper_at_minus_one=view(domain))


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    report=supporting("2.4",".63745859",".05581407",14,".3535269")
    dest=here/"exclusion.json"
    output=json.dumps(report,indent=2)+"\n"
    print(output)
    if sys.argv[1:]:
        dest.write_text(output,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==output
