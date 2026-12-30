"""Re-derive the square equations from fluxes using exact symbolic arithmetic."""
from pathlib import Path
import sys
import json
from sympy import Rational as R, Matrix, diag, symbols, zeros, factor, cancel, expand, Poly, solve

ROOT=Path(__file__).resolve().parent
a=R(19,21)
C=1-a*a
g=4-C
fp=g-4*C
y,e=symbols("y e")
u=C/(1-y*y)
d=u-1
t=u*(1-y)
T=u*(1+y)
one=Matrix([1]*4)
q=Matrix([t,T,0,0])
r=Matrix([T,t,0,0])
tests=[]


def check(f,name):
    if isinstance(f,Matrix):
        for v in f:
            assert cancel(v)==0,(name,factor(v))
    else:
        assert cancel(f)==0,(name,factor(f))
    tests.append(name)


def directional():
    x,z,h,b1,b2,b3,b4,c1,c2,c3,c4,L,U,V,A,B=symbols(
        "x z h b1 b2 b3 b4 c1 c2 c3 c4 L U V A B")
    S=Matrix([[A,1,0,V],[1,B,U,0],[0,U,0,x],[V,0,z,h]])
    b=Matrix([[b1,b2,b3,b4]])
    c=Matrix([c1,c2,c3,c4])
    eq={b1:-(b4*h+b3*x)/V,b2:-b4*z/U,c1:-(c4*h+c3*z)/V,c2:-c4*x/U}
    delta=b3*c3-b4*c4
    p=b3*c4
    k=b4*c3
    out=[]
    for i,j in [(2,3),(3,2)]:
        D=zeros(4)
        D[i,j]=1
        F=D*S-S*D
        dc=D*c
        db=-b*D
        v=0
        for s in range(4):
            for l in range(s+1,4):
                if (s,l)!=(2,3):
                    v+=(b[s]*c[l]-b[l]*c[s])*(F[s,l]-F[l,s])
                    continue
                v+=(b[s]*c[l]*x-b[l]*c[s]*z)*(F[s,l]/x-F[l,s]/z)
                v+=L*((db[s]*c[l]+b[s]*dc[l])*x+b[s]*c[l]*F[s,l]
                     -(db[l]*c[s]+b[l]*dc[s])*z-b[l]*c[s]*F[l,s])
        v=cancel(v.subs(eq))
        out.append(v)
    check(out[0]-((x-z+z*L)*delta+h*(p*L+k*(1-z/x))),"variation 34")
    check(out[1]-((x-z+x*L)*delta+h*(k*L+p*(x/z-1))),"variation 43")
    mat=Matrix([[x-z+z*L,p*L+k*(1-z/x)],[x-z+x*L,k*L+p*(x/z-1)]])
    check(mat.det()-(p*x-k*z)*((x-z)**2/(x*z)-L**2),"determinant")


def from_flows(mu,pairs):
    S=zeros(4)
    for i,j,f,n in pairs:
        S[i,j]=f/mu[i]
        S[j,i]=n/mu[j]
    for i in range(4):
        S[i,i]=-q[i]-sum(S[i,:])
    M=diag(*mu)
    adj=M.inv()*S.T*M
    check(S*one+q,"row sums")
    check(adj*one+r,"entry rates")
    check((r.T*M*S*q)[0]-fp,"density slope")
    D=-(S*q)-4*q+g*one
    E=-(adj*r)-4*r+g*one
    check((one.T*M*D)[0],"mean")
    check((r.T*M*D)[0],"entry orthogonal")
    return S,adj,M,D,E


def width(j):
    return (fp+u*C*(1+e)-2*u*u*y*j)/(2*u*u*y*y)


def mirror(signed):
    h=signed*a
    K=factor((e*(h-y*y)-h*g*d/u**2)/(y*(1-h)))
    j=y-K
    w=width(j)
    s=symbols("s")
    l=(1/(2*u))
    mu=[l,l,d*l,d*l]
    pairs=[(0,1,(w+j)/2,(w-j)/2),(0,3,(e+K)/2,(e-K)/2),
           (1,2,(e-K)/2,(e+K)/2),(3,2,(s+K)/2,(s-K)/2)]
    S,A,M,D,E=from_flows(mu,pairs)
    D=D.applyfunc(factor)
    J=Matrix([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]])
    check(J*S*J-A,"mirror")
    check(J*D-E,"mirror residual")
    check((E.T*M*D)[0],"fourth moment")
    H=(D[2]+D[3])/2
    check(y*(D[2]-D[3])-2*h*H,"signed branch")
    check(D[0]-d*(1-y)*H/y,"first residual")
    check(D[1]+d*(1+y)*H/y,"second residual")
    lam=factor(-(S*D)[0]/D[0])
    sol=solve(factor((S*D)[2]+lam*D[2]),s)
    assert len(sol)==1
    s0=factor(sol[0])
    check(S.subs(s,s0)*D+lam*D,"all eigenvector equations")
    low=factor(7999*(y+signed)*(21*y-19)*signed/1600)
    m=cancel(e+signed*K)
    check(m-(e-low)*m.diff(e),"positive bridge")
    if signed==1:
        check(m.diff(e)-(1-y)*(21*y+19)/(2*y),"bridge slope plus")
        test=s0+K
        check(test.subs(e,low)+421*(21*y-19)**2*(189*y+190)/(352800*y),"negative return")
        check(test.diff(e)+(21*y-19)**2*(21*y+20)/(882*y*y),"decreases plus")
    else:
        check(m.diff(e)-(1+y)*(21*y+19)/(40*y),"bridge slope minus")
        test=w-3*j
        poly=344757*y**3-627121*y**2+296763*y-7999
        check(test.subs(e,low)+poly/(1600*y),"negative width")
        check(test.diff(e)+(63*y**3+41*y*y+57*y-1)/(40*y*y),"decreases minus")
        for v in (poly,63*y**3+41*y*y+57*y-1):
            assert min(Poly(expand(v.subs(y,a+y)),y).all_coeffs())>0
    return {"K":str(K),"lambda":str(lam),"s":str(s0),"minimum_e":str(low),
            "test_at_endpoint":str(factor(test.subs(e,low))),"slope":str(factor(test.diff(e)))}


def zero_current():
    z,s=symbols("z s")
    H=u*e/d
    w=width(y)
    mu=[1/(2*u),1/(2*u),d*(1-z)/(2*u),d*(1+z)/(2*u)]
    pairs=[(0,1,(w+y)/2,(w-y)/2),(0,3,e*(1+z)/2,e*(1+z)/2),
           (1,2,e*(1-z)/2,e*(1-z)/2),(3,2,s,s)]
    S,A,M,D,E=from_flows(mu,pairs)
    v=g-H*u
    check(D-Matrix([d*(1-y)*v/y+z*d*H*t,-d*(1+y)*v/y-z*d*H*T,
                    g-H*T,g-H*t]),"zero current residuals")
    # Show that the weighted sum of the last two residuals is negative.
    lam=H*(u*y-z*d)/y
    target=(1+z)*d*(g-H*C)/(2*u*y*y)
    L=symbols("L")
    p=(S*D+L*D)[2:4,:]
    mix=factor((1-z)*p[0]+(1+z)*p[1])
    check(mix-(L-lam)*((1-z)*D[2]+(1+z)*D[3]),"weighted sum")
    check((S*D+lam*D)[2]-(S[2,3]-target)*(D[3]-D[2]),"central rate")
    e0=2*g*d/(u*C)
    poly=220941*y**4+9600*y**3-369722*y**2+151981
    check((w-3*y).subs(e,e0)+poly/(3200*y**2),"width at twice the threshold")
    coeffs=Poly(expand(poly.subs(y,a+y)),y).all_coeffs()
    assert min(coeffs)>0
    return {"coeffs":[str(v) for v in coeffs],"return":str(factor(target))}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("no -O")
    directional()
    obj={"C":str(C),"slope":str(fp),"minus":mirror(-1),"plus":mirror(1),
         "zero":zero_current(),"checks":tests}
    path=ROOT/"algebra.json"
    data=json.dumps(obj,indent=1)+"\n"
    print(len(tests),"algebraic checks completed")
    if sys.argv[1:]==["--write"]:
        path.write_text(data,encoding="utf8",newline="\n")
    else:
        assert not sys.argv[1:] and data==path.read_text(encoding="utf8")
