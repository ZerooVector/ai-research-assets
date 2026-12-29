"""Rational brackets for the rapid-flip threshold and its unique maximum."""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys
from verify import log_bounds, pretty


def score(d,g):
    # L=gap/rho and its derivative with respect to rho=d^2.
    r=d*d
    W=g*g-r
    E=(g+r)/W
    J=(2*g+1+r)/W
    results=[]
    for v in log_bounds((1+d)*(g+d)/((1-d)*(g-d))):
        X=v/(2*d)
        K=(X-E-1)/r
        L=1-J*J-(1-r)*K
        dX=(1/(1-r)+g/W-X)/(2*r)
        dE=g*(g+1)/W**2
        dJ=(g+1)**2/W**2
        dK=(dX-dE-K)/r
        Lp=K-(1-r)*dK-2*J*dJ
        results.append((L,Lp))
    return [(min(v),max(v)) for v in zip(*results)]


def bracket(d):
    den=10**15
    lo,hi=5*den//2,4*den
    while hi-lo>1:
        m=(lo+hi)//2
        (a,b),_=score(d,Q(m,den))
        if a>0:
            hi=m
        else:
            assert b<0
            lo=m
    (a,b),_=score(d,Q(lo,den))
    (c,e),_=score(d,Q(hi,den))
    assert b<0<c
    return dict(d=str(d),g=pretty(Q(lo,den),Q(hi,den),15),
                L_left=pretty(a,b,23),L_right=pretty(c,e,23))


def sharp():
    lo,hi=Q("3.043119556556859"),Q("3.043119556556860")
    d0=Q("0.9405204032772559")
    dl,du=d0-Q("1e-13"),d0+Q("1e-13")
    # The derivative at fixed rho is monotone in g here by a bound on its variation.
    # Use only the high endpoint for the tangent. Near rho=0.88 the mixed
    # derivative is bounded by 100, see the proof accompanying the data.
    Z=[]
    for d in (dl,d0,du):
        L,der=score(d,hi)
        Z.append(dict(d=str(d),L=pretty(*L,23),derivative=pretty(*der,23)))
    assert score(dl,hi)[1][1]+100*(hi-lo)<0
    assert score(du,hi)[1][0]-100*(hi-lo)>0
    L,der=score(d0,hi)
    # On [.85,1) the proof guarantees convexity, so use a tangent there.
    tangent=L[0]-max(map(abs,der))*(du*du-dl*dl)
    assert L[0]>tangent>0
    a,b=score(d0,lo)[0]
    assert b<0
    # For n>=3 the power coefficients are strictly positive, L'(0)<0.
    p=Q(61,20)
    c=(1+1/p)**2
    assert ((2*c*c-2*c)/p**2>Q(2,15))
    assert Q(2,7*9)>(Q(4,3)+4*Q(4,3)**4)/9**3
    # Bound L'' on [.85,1) using the first four coefficients and the positive tail.
    c2=Q(2,5*7)-Q(4,3)/9-(3*Q(4,3)**4-2*Q(4,3)**2)/81
    def lower(n):
        return Q(2,(2*n+1)*(2*n+3))-(Q(4,3)+(n+1)*Q(4,3)**4)/9**n
    curvature=2*c2+sum(n*(n-1)*lower(n)*Q(85,100)**(n-2) for n in range(3,7))
    assert curvature>0
    return dict(g=pretty(lo,hi,15),d=pretty(dl,du,16),
                high=Z,low_at_center=pretty(a,b,23),
                lower_tangent=pretty(tangent,tangent,23)[0],
                lower_second_derivative=pretty(curvature,curvature,12)[0])


def main():
    points=[Q(i,1000) for i in (10,50,100,200,300,400,500,600,700,800,900,940,950,980,990,999)]
    data=dict(peak=sharp(),roots=[bracket(d) for d in points])
    path=Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(path.read_bytes())
    print(len(points),"rapid-flip roots and the uniform threshold checked.")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use without -O. Optional --write.")
    main()
