"""Independent tests of the two-site formulas, the folding argument and a fifth phase."""
from fractions import Fraction as Q
from pathlib import Path
from math import comb, factorial, prod
from itertools import product
import sys
import json
from four import ax, HI, LO, POINT, objective, hbox
from bern import convert, halves
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"双向频谱"))
from witness import analyze


def graphcheck():
    count=0
    for i,j in product(range(-5,6),repeat=2):
        if i>j:
            continue
        x=Q(i,6)
        y=Q(j,6)
        U,V=1-x*x,1-y*y
        l,s=(1-x)*(1+y),(1+x)*(1-y)
        for e,z,w in product([Q(1,7),Q(1,2),Q(5,8)],[Q(0),Q(1,7),Q(2,3)],
                             [Q(0),Q(2,5),Q(8)]):
            if x==y and not z and not w:
                continue
            p=1-e
            A,B=p*U,e*V
            q,t=(z+w)*l/A,w*l/B
            c=3/(2*(y-x)+q+t)
            H1,H2=c*(l+q)/U,c*(l+t)/V
            b1=(H1*(1+x)-c*(1+y))/2
            b2=(H2*(1+y)-c*(1+x))/2
            assert 0<=b1 and 0<=b2 and b1*(1-x)+b2*(1-y)==Q(3,2)
            assert H1-b1-c>=0 and H2-b2-c>=0
            v1,v2=e/U,p/V
            R=(H2*v1*v1+H1*v2*v2+2*c*v1*v2)/(H1*H2-c*c)
            R0=(1-s/l)*A*B+B*z
            M=p*A+e*B+2*s*e*p+p*z
            E=A+B
            assert 1/(3*R)==U*V*(R0+(E+z)*w+w*w)/((M+w)*(R0+E*w))
            # Trace-free part of the actual generator in mass coordinates.
            diag=H1*U*U/e-H2*V*V/p
            gap=diag**2+4*c*c*U*U*V*V/e/p
            mix=diag*(e*x-p*y)-2*c*U*V*(x+y)
            dd=A-B+z
            assert mix**2/gap==(dd*(e*x-p*y)-2*s*e*p*(x+y))**2/(dd**2+4*s*s*e*p)
            if x<0<y and not w:
                r=z/(1+z)
                G=dd**2+4*s*s*e*p
                val=U*V*mix**2/(gap*M)
                for bound in (LO,HI):
                    f=ax_cached[bound]
                    # Test signs, scale factors and rational compression.
                    assert f.at(-x,y,p,r)==bound.denominator*(bound-val)*M*G*(1-r)**3
                if not z:
                    assert val==objective(-x,y,p)
                assert hpoly.at(-x,y,p)==9*(M-p*z)-25*U*V*(e*x*x+p*y*y)
            count+=1
    return count


def bernstein():
    checked=0
    for f in [ax_cached[LO],ax_cached[HI],hpoly]:
        A,shape,F=convert(f)
        dim=f.n
        n=prod(shape)
        point=[Q(2,9),Q(3,5),Q(7,11),Q(13,15)][:dim]
        low=[Q(0)]*dim
        step=[Q(1)]*dim
        fac=prod(factorial(i-1) for i in shape)
        for k in range(13):
            p=[a+h*t for a,h,t in zip(low,step,point)]
            den=prod(t.denominator**(N-1) for t,N in zip(point,shape))
            basis=[[comb(N-1,j)*t.numerator**j*(t.denominator-t.numerator)**(N-1-j)
                    for j in range(N)] for t,N in zip(point,shape)]
            expect=sum(a*prod(b) for a,b in zip(A,product(*basis),strict=True))
            assert len(A)==n and expect==den*fac*f.at(*p)
            checked+=1
            i=k%dim
            side=(k//2+k)%2
            A=halves(A,F[i])[side]
            step[i]/=2
            low[i]+=side*step[i]
            fac*=2**(shape[i]-1)
    return checked


def align():
    # Frequencies 7 and 7*(1+1/n) with orthogonal supports.
    # Shift the whole spectrum by the common ratio to the j-th power.
    # Exactly n-1 inner matches, with the scale of the j-th
    # spectral masses proportional to ratio^(-j).
    ans=[]
    for n in [2,4,8,16,32,64,128]:
        r=1+Q(1,n*n)
        u,v={},{}
        for j in range(n):
            u[7*r**j]=Q(1,n)*r**(-j)
            v[7*r**(j+1)]=Q(1,n)*r**(-j)
        same=u.keys()&v.keys()
        assert len(same)==n-1 and all(u[i]*r==v[i] for i in same)
        value=sum(u[i] for i in same)**2*r
        assert value>=(Q(n-1,n)*r**(-n))**2 and value<1
        ans.append({"copies":n,"intersections":len(same),"affinity_squared":
                    [value*10**12//1,-((-value)*10**12//1)]})
    return ans


ax_cached={q:ax(q) for q in [LO,HI]}
hpoly=hbox()
FIVE={"locations":["-.73753794",".61973691",".91424913"],
      "mass":[".35214767",".16740862","1.7224169"],"shifts":["9.56373495","18.7616582","41.18014904"]}


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use no flags or --write.")
    data=json.loads((ROOT/"four.json").read_bytes())
    n=graphcheck()
    b=bernstein()
    example=analyze(FIVE)
    assert Q(example["gain"][0])>Q(data["coefficient"][1])
    ans={"matrix_checks":n,"bernstein_checks":b,"alignment":align(),"input":FIVE,"five":example}
    p=ROOT/"cross.json"
    if sys.argv[1:]:
        p.write_text(json.dumps(ans,indent=1)+"\n",encoding="utf8",newline="\n")
    assert json.loads(p.read_bytes())==ans
    print(n,"networks,",b,"polynomial substitutions,",example["gain"])
