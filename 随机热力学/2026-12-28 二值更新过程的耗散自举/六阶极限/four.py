"""Bound the two-interior-site problem, including all shunts and repeated frequencies."""
from math import factorial
from bern import variables, convert, certify, halves, Q
from pathlib import Path
import json,sys
def prelim():
 U,V,p=variables(3);a=1-p
 h=U*V*(1-a*U-p*V)
 A=p*U;B=a*V;m0=A*p+B*a
 C=Q(9,25)
 l=C.numerator;d=C.denominator
 yield 'collect_shift',l*(m0*(A+B)+A*B)-d*h*(A+B)
 yield 'linear_shift',l*(m0+(A+B)*p+B)-2*d*h
 yield 'square_shift',l*(A+B)-d*h
def low():
 x,y,p=variables(3);a=1-p
 forms=[(x,x+(1-x)*y),(x-1,y),(-x-(1-x)*y,-x)]
 for i,(x,y) in enumerate(forms):
    U=1-x*x;V=1-y*y;sig=(1+x)*(1-y)
    h=U*V*(a*x*x+p*y*y)
    M=a*a*V+p*p*U+2*a*p*sig
    yield 'mean%d'%i,9*M-25*U*V*(a*x+p*y)**2
    if i!=1:
        yield 'same%d'%i,9*M-25*h
def hbox():
 u,v,p=variables(3)
 a=1-p;U=1-u*u;V=1-v*v;A=p*U;B=a*V;sig=(1-u)*(1-v)
 return 9*(A*p+B*a+2*a*p*sig)-25*U*V*(a*u*u+p*v*v)

def ax(C):
 u,v,p,j=variables(4)
 a=1-p;U=1-u*u;V=1-v*v;A=p*U;B=a*V;sig=(1-u)*(1-v)
 D=(A-B)*(1-j)+j
 G=D**2+4*(1-j)**2*sig**2*p*a
 N=D*(u*a+v*p)-2*(1-j)*sig*(u-v)*a*p
 M=(A*p+B*a+2*a*p*sig)*(1-j)+p*j
 return C.numerator*M*G-C.denominator*N*N*U*V*(1-j)

HI=Q("0.367692235200870764911393073138008961550466016459565344")
LO=Q("0.367692235200870764911393073138008961550466016459565343")
POINT=list(map(Q,[
 ".83086222496072549345650329554471293456813392461356027",
 ".65867783639192865309567116702725397871342142433823991",
 ".46012228796115558312028055415943232231786044112535621"
]))


def windows(m):
    den=2**m
    u,v,p=POINT
    return [tuple((t*den//1,den) for t in coords) for coords in [(u,v,p,0),(v,u,1-p,0)]]


def restricted(poly,area):
    arr,shape,groups=convert(poly)
    scale=1
    for n,(k,z),f in zip(shape,area,groups,strict=True):
        scale*=factorial(n-1)
        while z>1:
            assert z%2==0
            z//=2
            bit=int(k>=z)
            k-=bit*z
            arr=halves(arr,f)[bit]
            scale*=2**(n-1)
        assert k==0
    return min(arr),max(arr),scale


def positive(p,area,normalize):
    x,y,z=restricted(p,area)
    v=x*10**24//(z*normalize)
    assert v>0
    return v


def corner(area):
    # For *every* threshold between LO and HI, certify positive transverse
    # derivative and convexity of the gap at the winning face j=0.
    from itertools import product
    checks=[]
    for t in (LO,HI):
        f=ax(t)
        check=positive(f.diff(3),area,t.denominator)
        H=[[f.diff(i).diff(j) for i in range(3)] for j in range(3)]
        diag=[]
        for i in range(3):
            for j in range(i,3):
                l,r,den=restricted(H[i][j],area)
                scale=den*t.denominator
                diag.append([l*10**12//scale,-((-r*10**12)//scale)])
        checks.append((check,diag))
    bounds=[(min(i[0],j[0]),max(i[1],j[1])) for i,j in zip(checks[0][1],checks[1][1])]
    minors=[]
    for a,b,c,d,e,g in product(*bounds):
        minors.append((a,a*d-b*b,a*d*g+2*b*c*e-a*e*e-d*c*c-g*b*b))
    m=[min(z) for z in zip(*minors)]
    assert min(m)>0, (m,bounds)
    return {"box":[list(v) for v in area],"j_derivative_min_1e24":min(c[0] for c in checks),
            "hessian_1e12":[list(v) for v in bounds],"minors_min":m}


def objective(u,v,p):
    a=1-p
    U,V,t=1-u*u,1-v*v,(1-u)*(1-v)
    c=p*U-a*V
    G=c**2+4*a*p*t**2
    f=(c*(u*a+v*p)-2*t*(u-v)*a*p)**2
    m=U*p*p+V*a*a+2*a*p*t
    return f/G*U*V/m


def main():
    base=[certify(name,t,limit=50) for name,t in [*prelim(),*low()]]
    z=objective(*POINT)
    assert LO<z<HI
    assert ax(LO).at(*POINT,0)<0<ax(HI).at(*POINT,0)
    full=certify("axis",ax(HI),limit=420,guard=hbox())
    holes=windows(14)
    poly=ax(LO)
    exclude=certify("outside",poly,limit=106,guard=hbox(),holes=holes)
    assert all(any(j==i and n>0 for j,n in exclude["histogram"]) for i in (-2,-3))
    proof=[corner(area) for area in holes]
    def digits(t,n):
        return "0."+str(t*10**n//1).zfill(n)
    C=Q(256,2187)
    assert (HI*C*10**53//1)==(z*C*10**53//1)
    return {"point":[str(v) for v in POINT],"N":[str(LO),str(HI)],
            "coefficient":[digits(C*z,53),digits(C*HI+Q(1,10**53),53)],
            "global":base+[full,exclude],"local":proof}


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use normal Python with no extra flags.")
    out=main()
    p=Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        p.write_text(json.dumps(out,indent=1)+"\n",encoding="utf8",newline="\n")
    assert json.loads(p.read_bytes())==out
    print(out["coefficient"],flush=True)
