"""Audit raw paths and the independent quadratic form. Decimal tests are diagnostics."""
from decimal import Decimal as D, getcontext
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
import json
import sys
import audit as chains
import sixteen as cert

if not __debug__:
    raise RuntimeError("Run without -O.")
HERE=Path(cert.__file__).resolve().parent
getcontext().prec=86
d=D('.6')
s=D('.8')
r=s*s
a,b=1-d,1+d
g=D('2.4')
h=g+1
W=(g+d)*(g-d)
lam=D('-.35846')
beta=D('.302454')
K=2*h-r+beta*r+lam*(2*h+lam)/(1-beta)
Bstar=(2*h+lam)/(1-beta)
cut=a-(g+d)*(Bstar-b)/(g-d)
n=beta/W
q=1+lam
P=(g+q)/W
J=h*P-1+n*r
U=d*(b*(g+d)/(a*(g-d))).ln()
X0=U/(2*d*d)
base=1+r*(X0-P-n)
R0=(Bstar-1)/K
theta=D('4.717093')
tol=D('1e-64')
cap=D('.004')
err=D(0)
tests=0


def close(x,y):
    global err,tests
    tests+=1
    delta=abs(x-y)/(1+abs(x)+abs(y))
    assert delta<tol,(x,y,delta)
    err=max(err,delta)


def ge(x,y):
    global tests
    tests+=1
    assert x+tol*(1+abs(x)+abs(y))>=y,(x,y)


def hit(x,xiv):
    global tests
    tests+=1
    assert D(xiv.lo)/xiv.unit-tol<=x<=D(xiv.hi)/xiv.unit+tol, (x,xiv.lo,xiv.hi)


def iv(x):
    return cert.I(Q(x))


def zeta(x):
    v=min(b,max(a,x))
    e=(x-v)/(h-v)
    A=(1+e)/(h-v)
    Z=(W.sqrt()/(h-v)).ln()+e-e*e/2
    C=((2*h-r+beta*r+lam*x)*A-J*x+2*base+J*(1-g)+lam)/2
    hval=base+16*(C-base)/15
    el=(hval/base).ln()*15/16
    fwd=h*P-X0+(x-2*h-lam)*A+Z
    rev=-1-X0+P*x-Z
    return (h-W*A,C,hval,el,fwd,rev)


def lp(x,y,m,z):
    k0,l0=(zeta(x),zeta(y))
    def value(x,y,k,l):
        return k[4]+l[5]+n*(k[0]*y+r)
    return (m*value(x,y,k0,l0)+z*value(y,x,l0,k0))/2


def clip(x):
    return min(cap,max(-cap,x))


def coeff(v):
    xi=(v-b)/(g-d)
    inside=0<=xi<=D('.08') or -D('.08')<=xi<0
    j=0 if xi>=0 else 1 if v>=a else 2
    u=[xi,(b-v)/(2*d),(a-v)/(g+d)][j]
    y=cert.endpoint(cert.c,j,iv(u))
    F,C,A,L,_,_=zeta(v)
    hit(C,cert.D+y[0])
    if inside and xi:
        hit(L,cert.logweight(y[0]))
    return (v,inside,L,y,cert.mass(cert.c,y[0],16).sqrt())


def poly():
    X=[b+(g-d)*D(u) for u in ['-.08','-.066','-.04','-.018','-.0025','-1e-9','0',
                               '1e-9','.002','.0025','.016','.043','.073','.08','.081','.15','2','4']]
    X.extend((a,a-D('.05'),a-3,a-12,D('.85'),D('.97')))
    points=[coeff(x) for x in X]
    for x,y in product(points,repeat=2):
        v,u=x[0],y[0]
        v0=zeta(u)[0]
        M,N,R,_=cert.coefficients(cert.c,x[3],y[3])
        exact=lp(v,v0,b/2,a/2)
        first=lp(v,v0,b,-a)
        old=x[3][-1]*y[3][-1]
        hit(d*(b/a).ln()/2+exact,M-old)
        hit((b/a).ln()+2*d+first,N)
        hit(d*(b/a).ln()/2+exact+4,R+old)
        if not (x[1] and y[1]):
            continue
        S=(x[2]+y[2])/2
        T=(x[2]-y[2])/2
        M,N,R=cert.dual(iv(S),iv(T))
        for w in [-D(1)/3,D('-.1'),D(0),D('.03'),D('.14'),D('.75'),D('.999')]:
            yy=((1+w)/(1-w)).ln()
            ang=yy-theta*S
            c1=(ang.exp()+(-ang).exp())/2
            value=base*S.exp()*(1-w*w)*(1+(T*T/15-D('.14')*(T-clip(T))**2-2*T**4)/2-D('.065')*(c1-1))
            hit(value,M+iv(w)*(N+iv(w)*R))
    return len(points)**2


def nets():
    for tag,pi,T,M in chains.inputs():
        if tag!='infinite':
            yield tag,pi,T,M
    ref=json.loads((Path(chains.__file__).with_name("witness.json")).read_bytes())['selected']
    v=chains.field
    yield 'witness',list(map(v,ref['pi'])),*[[list(map(v,row)) for row in ref[t]] for t in ('T','M')]
    # Split the reference phases into four children each and perturb directed flip flows.
    # Every child has four visible targets. The other edges enforce stationarity.
    for eps in map(D,('0','1e-11','.0004','.001','.002','.005','.009','.015','.024','.04','.1','.18')):
        pi=[D(1)/16]*16
        T=[[D(0)]*16 for _ in pi]
        M=[[D(0)]*16 for _ in pi]
        for i,j in product(range(4),repeat=2):
            for group in range(4):
                at=group*4+i
                M[at][(group^3)*4+j]=[a,b][group%2]/4
                T[at][(group^1)*4+j]=[g+d,g-d][group%2]/4
        for i,j in product(range(4),repeat=2):
            # A zero-sum perturbation of the forward channels. Compensate net current.
            v=eps*(i-1)*D('.085')*(2*j-3)
            M[i][12+j]+=v
            T[12+j][8+i]+=v
            M[8+i][4+j]+=v
            T[4+j][i]+=v
        assert min(t for row in M for t in row)>=0
        for i in range(16):
            T[i][i]=-sum(M[i])-sum(T[i])
        yield 'many_'+str(eps),pi,T,M


def net(tag,pi,T,M):
    n0=len(pi)
    idx=range(n0)
    dot=chains.dot
    u=[sum(row) for row in M]
    close(sum(pi),1)
    close(dot(pi,u),1)
    for i in idx:
        close(sum(T[i]),-u[i])
        close(sum(pi[j]*(M[j][i]+T[j][i]) for j in idx),0)
    R=chains.solve([[lam*(i==j)-T[i][j]-beta*M[i][j] for j in idx] for i in idx],[D(1)]*n0)
    assert min(R)>0
    X=[max(cut,Bstar-K*v) for v in R]
    vals=[zeta(v) for v in X]
    # Independently construct the two path recursions from opposite ends.
    fwd=[pi]
    back=[[D(1)]*n0]
    for _ in range(16):
        fwd.append([sum(fwd[-1][i]*M[i][j] for i in idx)/s for j in idx])
        back.append([t/s for t in chains.mv(M,back[-1])])
    b16=sum(fwd[-1])
    for i in range(17):
        close(dot(fwd[i],back[16-i]),b16)
    Wt=[]
    cl=[]
    for i in idx:
        xc,_,weight,logw,_,_=vals[i]
        y=X[i]
        sign=1 if abs(y-b)<=D('.144') else -1 if abs(xc-b)<=D('.144') else 0
        lam0=D(0)
        if sign:
            # Subtract the ideal rapid log-count in alternating positions.
            assert back[1][i]>0
            va=sum((back[t][i].ln()-(t%2)*sign*(b/a).ln()/2)*
                   (5 if t in [1,15] else 1)/16 for t in range(1,16))
            lam0=clip((va-logw)/(sign*theta-D(7)/30)-logw)
        cl.append(lam0)
        row=[weight*(1+(D(16)/15-2*(t%2))*lam0) for t in range(1,16)]
        close(sum(row),15*weight)
        Wt.append([v/back[t][i] for t,v in enumerate(row,1)]+[base])
    sigma=total=hidden=edges=mass=D(0)
    local=tight=flip=0
    for i,j in product(idx,repeat=2):
        if j<=i:
            continue
        F=pi[i]*(T[i][j]+M[i][j])
        G=pi[j]*(T[j][i]+M[j][i])
        if not (F or G):
            continue
        gain=(F-G)*(F/G).ln()
        sigma+=gain
        if not M[i][j]:
            hidden+=gain
            continue
        flip+=1
        if G>F:
            i,j=j,i
            F,G=G,F
        FF=F*sum(Wt[i][t]*back[t][j] for t in range(16))
        GG=G*sum(Wt[j][t]*back[t][i] for t in range(16))
        mass+=(FF+GG)/(s*16)
        drift=lp(X[i],X[j],F,G)
        total+=2*drift
        x,y=vals[i][3],vals[j][3]
        z0,z1=(x+y)/2,(x-y)/2
        m=base*z0.exp()
        scale=(F*G).sqrt()/s
        rr=(FF+GG)/(32*(F*G).sqrt())
        margin=gain+2*drift+4*scale*rr
        edges+=margin
        ge(margin,D(0))
        ge(rr,m*D('.9999924'))
        if abs(X[i]-b)<=D('.144') and abs(vals[j][0]-b)<=D('.144'):
            local+=1
            ang=((F/G)/(b/a)).ln()/2-theta*z0
            resid=0
            for ix,jx,side,F0,G0 in ((i,j,1,F,G),(j,i,-1,G,F)):
                for t in range(16):
                    correction=1+(D(16)/15-2*((t+1)%2))*cl[ix] if t!=15 else D(1)
                    ratio=(F0/G0).sqrt()*Wt[ix][t]*back[t][jx]/m/correction
                    v0=side*z1*(D(1)/15 if t!=15 else -1)
                    resid=max(resid,abs(ratio.ln()-v0))
            if resid<D('.10'):
                tight+=1
            ge(rr,m*(1+(z1*z1/15-D('.14')*(z1-clip(z1))**2-2*z1**4-D('.065')*ang**2)/2))
    bal=dot(pi,[y[1] for y in vals])+base*(b16-1)/16
    close(bal,mass)
    target=U-K*K/W*(dot(pi,R)-R0)-base*(b16-1)/8
    ge(sigma-target,edges)
    ge(hidden, U-K*K/W*(dot(pi,R)-R0)+total+2*dot(pi,[y[1] for y in vals]))
    if tag=='many_0':
        close(sigma,target)
        close(b16,1)
        close(dot(pi,R),R0)
    return dict(name=tag,N=n0,visible=flip,near=local,small=tight,
                clipped=sum(int(abs(y)==cap) for y in cl),b16=format(b16,'.16g'),
                sigma=format(sigma,'.18g'),edge_sum=format(edges,'.8g'),
                bound=format(target,'.18g'))


def form(x0, ep, em, qp, qm):
    # An independent scalar evaluator. Variables are interleaved, bias first.
    y,b0=x0[:2]
    x=[[Q(0)]+x0[2+idx::2]+[Q(0)] for idx in (0,1)]
    total=Q(0)
    for idx,(sg,scale,sw) in enumerate(((1,qp,ep),(-1,qm,em))):
        row=x[idx]
        alt=(sum(row[1:16])+4*row[1]+4*row[15])/16
        arg=sg*b0+sw*(alt+sg*y)/(sg*Q(4717093,1000000)-Q(7,30))
        dlt=[x[1-idx][t]-row[t+1] for t in range(16)]
        first=sum(dlt[1:-1:2])*16-sum(dlt[::2])*14
        total+=Q(22,25)*sum(j*j for j in dlt)+2*scale*arg*first/15
    return total/32+Q(7,50)*b0*b0+Q(13,200)*y*y


def bareiss(A):
    den=1
    ncol=len(A)
    for k0 in range(ncol):
        t=A[k0][k0]
        assert t>0
        for i in range(k0+1,ncol):
            for j in range(k0+1,ncol):
                val,rem=divmod(t*A[i][j]-A[i][k0]*A[k0][j],den)
                assert rem==0
                A[i][j]=val
        den=t
    return den


def matrices():
    from math import lcm
    n=32
    E=[[Q(i==j) for i in range(n)] for j in range(n)]
    dets=[]
    for v1,v2,qa,qb in product([0,1],[0,1],[Q(499,500),Q(501,500)],[Q(499,500),Q(501,500)]):
        def fun(x):
            return form(x,v1,v2,qa,qb)
        # Polarize by basis sums, then use fraction-free leading determinants.
        A=[[Q(0)]*n for _ in E]
        diag=[fun(row) for row in E]
        for i in range(n):
            A[i][i]=diag[i]
            for j in range(i):
                val=fun([a+b for a,b in zip(E[i],E[j])])
                A[i][j]=A[j][i]=(val-diag[i]-diag[j])/2
        div=lcm(*(t.denominator for row in A for t in row))
        det=bareiss([[int(x*div) for x in row] for row in A])
        dets.append(Q(det,div**n))
    return dict(tested=len(dets),dimension=n,smallest_det=str(min(dets)),largest_det=str(max(dets)))


def main():
    samples=poly()
    rows=[net(*u) for u in nets()]
    assert any(row["clipped"] for row in rows)
    assert any(0<row["small"]<row["near"] for row in rows)
    out=dict(matrices=matrices(),decimal_precision=getcontext().prec,
             decimal_tests=tests,edge_pairs=samples,largest_error=format(err,'.8g'),
             networks=rows)
    raw=json.dumps(out,indent=2)+'\n'
    dest=HERE/'sixteen_audit.json'
    if sys.argv[1:]==['--write']:
        dest.write_text(raw,encoding='utf8',newline='\n')
    assert dest.read_text(encoding='utf8')==raw
    print(tests,"checks on",samples,"pairs and",len(rows),"networks, 16 integer matrices")


if __name__=="__main__":
    if sys.argv[1:] not in ([],['--write']):
        raise ValueError('optional --write only')
    main()
