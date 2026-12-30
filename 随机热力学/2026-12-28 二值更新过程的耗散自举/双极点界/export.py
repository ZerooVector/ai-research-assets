"""Round a candidate, prepare an independent Picone test polynomial."""
import numpy as np, json,sys,ast
from pathlib import Path
from numpy.polynomial import Legendre,Chebyshev,Polynomial
from scipy.integrate import solve_ivp
from scipy.fft import dct
from level import Var
def convert(n,k,ng,slack,eps,a,z_degree,margin):
    a=np.array(a)
    B=Var(n,k,k,ng=ng,slack=slack)
    r,b,d,c=B.decode(a)
    g=r*b*(c-b)/(d-b)
    h=r*d*(c-d)/(d-b)
    s=(c-b)*(c-d)/(r*c)
    z=a[4:4+2*k]
    Z=a[4+2*k:]
    t=B.build(z).eval(Z,[r,b,d,c],True)
    T=[Legendre(np.column_stack((z[:k],np.zeros(k))).flatten()),
       Legendre(np.column_stack((np.zeros(k),z[k:])).flatten())]
    T1,T2=T
    D1,D2=[t.deriv() for t in T]
    def F(x,y):
        a,b,u,v=T1(x),T2(x),D1(x),D2(x)
        m=1-a*a-b*b
        return [y[1],-((u*u+v*v)/m+((a*u+b*v)/m)**2)*y[0]-margin]
    sol=solve_ivp(F,[0,1],[1.,0.],rtol=5.e-14,atol=1.e-15,method="DOP853",dense_output=True,max_step=.005)
    xx=np.cos(np.linspace(0,np.pi,1025))
    pp=F(xx,sol.sol(abs(xx)))[1]
    y=dct(pp,type=1)/(len(xx)-1)
    y[0]*=.5
    check=Chebyshev(y[:z_degree+1]).integ(2,k=[0,1])
    print(n,'raw',t['v'],'z(1)',sol.y[0,-1], 'resid',max(abs(check.deriv(2)(xx)-pp)), 'margin',margin)
    def fmt(q):return f"{q:.16f}"
    def pack(q):return [fmt(u) for u in q]
    return dict(n=n,frequency={name:fmt(t) for name,t in zip(("r","b","d","c"),(r,b,d,c))},C=fmt(t['C']),
                f=pack(Z[:n]/np.sqrt(g)),p=pack(Z[n:2*n]/np.sqrt(s)),slack=pack(Z[2*n:]),t1=pack(z[:k]*np.sqrt(h/g)),
                t2=pack(z[k:]*np.sqrt(h/s)),zpp=pack(y[:z_degree+1:2]),
                search=dict(nt=k,nquad=ng,nslack=slack,fit_eps=eps,ode_margin=margin))
if __name__=="__main__":
    dest=Path(sys.argv[1])
    if dest.exists():raise RuntimeError("choose a new file")
    choices={10:(100,.001),16:(140,.0005),24:(200,.0003),32:(230,.0001),40:(300,.00003)}
    results=[]
    for line in Path("run.txt").read_text(encoding="utf8").splitlines():
        if line.startswith("solved"):
            _,n,k,ng,slack,eps,coeff=line.split(' ',6)
            n=int(n)
            results.append(convert(n,int(k),int(ng),int(slack),float(eps),ast.literal_eval(coeff),*choices[n]))
    dest.write_text(json.dumps(results,indent=2)+"\n",encoding="utf8",newline="\n")
