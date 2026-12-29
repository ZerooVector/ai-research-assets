"""Critical sensor inequality. Outward rounding, no optimizer and no floating-point tests."""
from fractions import Fraction as Q
from pathlib import Path
from functools import lru_cache
import json
import sys
from curvature import I
from verify import pretty

if not __debug__:
    raise ValueError("Run without -O.")


def exact(x):
    return I(Q(x))


def view(x, places=14):
    return pretty(Q(x.lo, I.unit), Q(x.hi, I.unit), places)


def pos(*args):
    if any(a.lo <= 0 for a in args):
        raise ArithmeticError([view(x) for x in args])


def atanh0(x):
    """Scalar endpoint, up to the outward rounding of one third."""
    assert 0 <= x and 3*x <= I.unit+5
    a=I.make(x,x)
    b=a*a
    v=I(0)
    for j in range(21,-1,-1):
        v=I(Q(1,2*j+1))+b*v
    den=45*(1-b)
    return a*v + I.make(0,(a*b**22/den).hi)


def atanh(x):
    return I.make(atanh0(x.lo).lo,atanh0(x.hi).hi)


d=exact("0.6")
r=exact("0.64")
s=exact("0.8")
z=d*d
a=1-d
b=1+d
x0=2*atanh(I(1)/3)
GLO=Q("2.384987917852544361")
GHI=GLO+Q(1,10**18)
G=I(GLO,GHI)
END=Q("2.61")
dq=exact("0.52")
dn=exact("-0.052")
e=8*d/3
f=exact("1.1")
left=-I(1)/3


def control(g):
    W=g*g-z
    m=r*((x0+atanh(d/g))/d-g/W)
    return m*m+4*z*(g+1)*(g+z)/W**2-1


def critical(g,signal=d):
    """Exact linear system at the algebraic contact. No fit to small eigenvalues."""
    v=signal**2
    w=1-v
    W=g*g-v
    A=(g+1)/W
    B=(g+v)/W
    m=(1-4*v*A*B).sqrt()
    c=2*B/(1+m)
    K=g*g+v+2*g*v
    aa=1-v*c*A
    ab=-K-v*c*w
    ba=A+c*w/W
    bb=w*(1+c)
    det=aa*bb-ab*ba
    pos(det)
    q=(v*c*B*bb-ab*B)/det
    n=(aa*B-v*c*B*ba)/det
    return q,n


q0,n0=critical(G)


class Data:
    def __init__(self,g):
        self.g=g
        self.q=q=q0+dq*(g-G)
        self.n=n=n0+dn*(g-G)
        self.W=W=g*g-z
        self.t=t=g+d
        self.u=g-d
        self.h=g+1
        self.beta=n*W
        self.P=P=(g+q)/W
        self.E=g*P-1
        self.T=T=(g+1)*P-1+n*r
        self.D=D=1+r*((x0+atanh(d/g))/d-P-n)
        self.C=2*(2-D)
        self.L=self.E+n*(g-z)
        self.Y=z*T+r*self.L
        self.k=g*g+z+2*g*z
        self.bound=(1+(P+n*(1+g))*t/(1-n*W))

    def slopes(self):
        g,q,n,W,T,D,P=self.g,self.q,self.n,self.W,self.T,self.D,self.P
        P1=(1+dq-2*g*P)/W
        T1=P+self.h*P1+dn*r
        D1=r*(-1/W-P1-dn)
        Y1=z*T1+r*(P+g*P1+dn*(g-z)+n)
        K1=dn*self.k+2*n*(g+z)
        i=dq-K1-z*(2*T*T1-T*T*D1/D)/D
        j=dq+K1-(2*self.Y*Y1+self.Y**2*D1/(2-D))/(2-D)
        return i,j

    def requirements(self):
        b0=self.bound
        beta=self.beta
        hp=self.h+self.q-1
        M=hp**2-self.W-2*beta*(self.g+z)-beta**2*r
        return dict(q=self.q,below=1-self.q,n=self.n,tilt=1-beta,weight=self.T,
                    resolvent=M,step=exact("4.3")-b0,
                    tail=self.T-(1-self.q)*(b0-1)/self.t,
                    end=self.D+exact("4.3")*d*self.T+(self.q-1)*exact("4.3")**2/2,
                    inside=self.D-self.T*(self.g-self.W.sqrt()),
                    D=self.D,second=2-self.D)



def logs(w):
    """For w<=0, S_j=sum_{k>=0} w^k/(j+k) = integral_0^1 t^(j-1)/(1-tw) dt."""
    assert w.hi<=0
    return (I.make((1/(2*(1-w))).lo,I.unit//2),
            I.make((1/(3*(1-w))).lo,(I(1)/3).hi))


def near(c,R,V):
    X=I(1) if V[0]>0 else I(-1)
    Y=V[1]
    R2=R**2
    def unit(x):
        if x.lo>=0:
            return I(0), (c.q-1)*x**2/2, I(0), I(0)
        assert x.hi<=0
        w=R*x
        pos(2*d+c.u*w)
        S2,S3=logs(w)
        U=c.t*x**2/(2*(1-w))
        H=c.T*U
        F=((c.q-d)/(2*(1-w))+d*S3)*x**3
        L=(c.P+c.n*a)*U-S2*x**2
        return U,H,F,L

    ux,hx,fx,lx=unit(X)
    uy,hy,fy,ly=unit(Y)
    m=(X+Y)/2
    delta=X-Y
    hd=c.T*d*delta
    H2=(hx+hy)/2
    Hd=hx-hy
    H1=c.T*d*m
    H=H1+R*H2
    F3=(fx+fy)/2
    F2=c.q*(X**2+Y**2)/4+R*F3
    L2=(lx+ly)/2
    cross=ux*Y+uy*X
    K3=c.n*b*(c.t*cross+2*R*ux*uy)/2
    K2=c.n*c.k*X*Y/2+R*K3
    J0=hd**2/(8*c.D)
    sx=(c.D+R*(c.T*d*X+R*hx)).sqrt()
    sy=(c.D+R*(c.T*d*Y+R*hy)).sqrt()
    J2=(hd+R*Hd)**2/(2*(sx+sy)**2)
    J3=(Hd*(2*hd+R*Hd)/8 + J0*(R*J2/2-H))/(c.D+R*H-R2*J2/2)
    A3=F3+K3-J3
    B2=2*d*(F2-H2)-2*r*L2+c.n*((d*(z+c.g**2)+2*d*c.g)*X*Y+
                                    R*b*(c.t*cross+2*R*ux*uy))
    C1=-2*H+R*(F2+K2+J2)
    j=c.Y*m/c.C
    # Expand Q(w) around w=R*j. The quadratic remainder is least at -1/3.
    w=R*j
    curv=c.C+R*C1+e*(left+2*w)+f*((left+w)**2+2*w**2)
    if curv.lo<=0 or w.lo<left.hi:
        return None
    B3=A3+j*B2+j**2*C1+e*j**3+f*R*j**4
    grad=B2+2*j*C1+3*e*j**2+4*f*R*j**3
    margin=B3-R*grad**2/(4*curv)
    return margin,curv

def ranges(lo,hi,n):
    step=(hi-lo)/n
    for j in range(n):
        yield I(lo+step*j,lo+step*(j+1))


class Jet:
    """Value, g derivative and g second derivative."""
    def __init__(self,u,v=0,w=0):
        if isinstance(u,Jet):
            self.v,self.d,self.dd=u.v,u.d,u.dd
        else:
            self.v,self.d,self.dd=I(u),I(v),I(w)
    def __add__(self,x):
        t=Jet(x)
        return Jet(self.v+t.v,self.d+t.d,self.dd+t.dd)
    __radd__=__add__
    def __neg__(self):
        return Jet(-self.v,-self.d,-self.dd)
    def __sub__(self,x):
        return self+(-x)
    def __rsub__(self,x):
        return -self+x
    def __mul__(self,x):
        t=Jet(x)
        return Jet(self.v*t.v,self.v*t.d+self.d*t.v,
                   self.dd*t.v+2*self.d*t.d+self.v*t.dd)
    __rmul__=__mul__
    def inverse(self):
        iv=1/self.v
        return Jet(iv,-self.d*iv**2,iv**2*(2*iv*self.d**2-self.dd))
    def __truediv__(self,x):
        return self*Jet(x).inverse()
    def __rtruediv__(self,x):
        return self.inverse()*x


def absmax(v):
    return Q(max(v.hi,-v.lo),I.unit)


def derivative_tests(c):
    # Outside H: x=ell, inside M: x=-2dv/(g-d), outside L: low endpoint.
    # Scales for function bounds are ell, v and 1+ell, respectively.
    g=Jet(c.g,1)
    n=Jet(c.n,dn)
    q=Jet(c.q,dq)
    t=g+d
    u=g-d
    W=u*t
    P=(g+q)/W
    E=g*P-1
    T=(g+1)*P-1+n*r
    y=Jet(atanh(d/c.g),-d/c.W,2*d*c.g/c.W**2)
    D=1+((y+x0)/d-P-n)*r
    A=P*d-y
    # Upper and lower values for both H's and upper bounds on h_i/scale etc.
    kmax=Q("4.3")
    v=I(0,1)
    ell=I(0,kmax)
    all_rows=[]
    for typ in range(3):
        if typ==0:
            h=T*d+(q-1)*ell/2
            L=E+n*(g-z)
            F=q/2
            plus=t
            minus=-u
        elif typ==1:
            x=-2*Jet(d)/u
            frac=1/(1-x*v)
            U=t*x*x*frac/2
            h=T*(x*d+U*v)
            plus=t*x*frac
            minus=Jet(2*d)
            # -log(1-xv)-xv divided by v^2, used only through derivatives.
            m=Jet(0,(frac*x*x.d).v,(frac*x*x.dd+frac*frac*x.d**2).v)
            F=(q-d)*x*x*frac/2+m*d
            L=(E+n*(g-z))*x+((P+n*a)*U-m)*v
        else:
            inv=1/(1+ell)
            ratio=I(0,1)
            h=T*d*ratio+(q-1)*ell*ratio/2
            plus=-u*ratio-2*d*inv
            minus=t*ratio+2*d*inv
            F=q*ratio**2/2+(A*inv+E*ratio)*2*d*inv
            L=-2*(A+n*d)*inv-(E+n*(g+z))*ratio
        all_rows.append((h,L,F,plus,minus))
    B=[max(absmax(row[j].dd) for row in all_rows) for j in range(3)]
    h0=max(absmax(row[0].v) for row in all_rows)
    P2=max(absmax((n*i[3]*j[3]).dd) for i in all_rows for j in all_rows)
    N2=max(absmax((n*i[4]*j[4]).dd) for i in all_rows for j in all_rows)
    D2=absmax(D.dd)
    # Value lower bound from endpoint evaluation for the concave h(ell).
    l=I(kmax)
    H0=Q(7,10)
    pos(c.D+c.T*d*l+(c.q-1)*l**2/2-H0,c.D-c.T*(c.g-c.W.sqrt())-H0)
    H1=Q(4)
    pos(H1-c.D-(c.T*d)**2/(2*(1-c.q)))
    # Bound second derivatives after dropping the negative Hessian of -J.
    J2=D2*h0**2/(4*H0**2)+h0*B[0]/(2*H0)
    comb=(Q(8,5)*P2+Q(2,5)*N2)/2
    G2=Q(8,5)*B[2]+comb+J2 + (1+Q(3,5))*B[0]/2+Q(16,25)*B[1]/2
    U2=2*D2+(1+Q(3,5))*B[0]+Q(16,25)*B[1]
    # Interpolation across one endpoint. Only an upper bound is needed.
    # In the original edge formula the geometric mean is concave in either
    # outer coordinate. The only remaining second derivative is den/2.
    ext=Q(8,5)
    pos(a+c.q-1,c.P)
    middle=(2*d)**2*c.W/c.u**3 * (c.T*(I(H1)/H0).sqrt()/2+
                                         c.n*Q(16,5)*c.t*l)
    return dict(H=h0,hgg=B[0],Lgg=B[1],Fgg=B[2],pgg=P2,ngg=N2,
                Dgg=D2,Jgg=J2,at_g=G2,at_w=U2,outer=ext,middle=absmax(middle))

def endpoint(c,kind,w):
    if kind==0:
        u=d*w
        v=c.g*w
        H=c.T*u+(c.q-1)*w**2/2
        F=c.q*w**2/2
        L=c.L*w
        scale=w
    elif kind==1:
        x=-2*d*w/c.u
        U=c.t*x**2/(2*(1-x))
        u=d*x+U
        v=c.g*x+U
        H=c.T*u
        N=-2*atanh(-x/(2-x))-x
        F=(c.q-d)*x**2/(2*(1-x))+d*N
        L=c.L*x+(c.P+c.n*a)*U-N
        scale=w
    else:
        A=c.P*d-atanh(d/c.g)
        u=d*w
        v=-2*d-c.g*w
        H=c.T*u+(c.q-1)*w**2/2
        F=c.q*w**2/2+2*d*(A+c.E*w)
        L=-2*(A+c.n*d)-(c.E+c.n*(c.g+z))*w
        scale=1+w
    return H,F,L,u,v,scale**2,(c.D+H).sqrt()


def coefficients(c,i,j):
    h1,f1,l1,u1,v1,y1,s1=i
    h2,f2,l2,u2,v2,y2,s2=j
    hf=(h1+h2)/2
    ff=(f1+f2)/2
    lf=(l1+l2)/2
    K=(s1-s2)**2/2
    A=u1*u2+v1*v2
    B=u1*v2+v1*u2
    F=ff+c.n*(A+d*B)/2
    return F-K,2*d*(ff-hf)-2*r*lf+c.n*(d*A+B),c.C+F-2*hf+K,y1+y2


def quartic(a0,b0,c0):
    # Endpoint values and derivatives give Bernstein coefficients. Subdivide only as needed.
    low=I.make(left.lo,left.lo)
    one=I(1)
    def scale(u):
        return a0+u*(b0+u*(c0+u*(e+u*f)))
    def grad(u):
        return b0+u*(2*c0+u*(3*e+u*4*f))
    def test(u,v):
        w=v-u
        p=scale(u)
        h=scale(v)
        if p.lo<=0 or h.lo<=0:
            return None
        m=grad(u)
        n=grad(v)
        return (p.lo,(p+w*m/4).lo,(p+w*m/2+w**2*(c0+u*(3*e+6*f*u))/6).lo,
                (h-w*n/4).lo,h.lo)
    def bisect(a):
        i,j,k,l,m=a
        mid=i+4*j+6*k+4*l+m
        return ((i*16,(i+j)*8,(i+2*j+k)*4,(i+3*j+3*k+l)*2,mid),
                (mid,(j+3*k+3*l+m)*2,(k+2*l+m)*4,(l+m)*8,m*16))
    coeff=test(low,one)
    if not coeff:return 0
    stack=[(0,coeff)]
    result=1000*I.unit
    while stack:
        dep,t=stack.pop()
        lo=min(t)
        if lo>0:
            result=min(result,lo>>(4*dep))
        elif dep>=21 or t[0]<=0 or t[4]<=0:
            return 0
        else:
            x,y=bisect(t)
            stack.append((dep+1,x))
            stack.append((dep+1,y))
    return result


def outer(c,tau,step=0):
    g=c.g
    def pen(k,lo,hi):
        return (5 if k==1 else 2)*I(hi-lo)**2/8
    def bounds(k):
        if k==0:return [Q(0),Q("0.025"),Q("4.3")]
        if k==1:return [Q(0),Q("0.035"),Q(1)]
        return [Q(0),Q("4.3")]
    @lru_cache(None)
    def point(k,x):
        return endpoint(c,k,I(x))
    @lru_cache(None)
    def base(k,x,l,y):
        A,B,C,T=coefficients(c,point(k,x),point(l,y))
        return A-3*tau*T,B,C-2*tau
    @lru_cache(None)
    def can(k,x,l,y,pen_hi):
        A,B,C=base(k,x,l,y)
        return quartic(A-I.make(pen_hi,pen_hi),B,C)
    def go(k,u,v,l,h,j,dep):
        nonlocal nodes,near_boxes,leaves,maxdep,min_unit
        nodes+=1
        maxdep=max(maxdep,dep)
        if dep>45 or nodes>2000000:
            raise ValueError(view(g),k,float(u),float(v),l,float(h),float(j),dep)
        if k<2 and l<2 and u==0 and h==0 and v<=bounds(k)[1] and j<=bounds(l)[1]:
            near_boxes+=1
            return
        px=pen(k,u,v)
        py=pen(l,h,j)
        width=px.hi+py.hi
        val=1000*I.unit
        for x in (u,v):
            for y in (h,j):
                t=can(k,x,l,y,width)
                val=min(t,val)
                if not val:break
            if not val:break
        if val:
            min_unit=min(val,min_unit)
            leaves+=1
            return
        if px.hi>py.hi or (not step and px.hi==py.hi):
            m=(u+v)/2
            go(k,u,m,l,h,j,dep+1)
            go(k,m,v,l,h,j,dep+1)
        else:
            m=(h+j)/2
            go(k,u,v,l,h,m,dep+1)
            go(k,u,v,l,m,j,dep+1)
    nodes=leaves=near_boxes=maxdep=0
    min_unit=1000*I.unit
    for k in range(3):
        for l in range(k,3):
            X=bounds(k)
            Y=bounds(l)
            for u,v in zip(X,X[1:]):
                for h,j in zip(Y,Y[1:]):
                    go(k,u,v,l,h,j,0)
    results=dict(g=view(g,18),nodes=nodes,exterior=leaves,local=near_boxes,
                 depth=maxdep,units_min=min_unit,points=point.cache_info().currsize,
                 pairs=base.cache_info().currsize,tests=can.cache_info().currsize)
    point.cache_clear()
    base.cache_clear()
    can.cache_clear()
    return results

def run(nseg,step):
    sums={}
    lower={}
    def collect(name,val):
        lower[name]=min(lower.get(name,10**25),val.lo)
    wants=[]
    passed=0
    for g in ranges(GLO,END,nseg):
        c=Data(g)
        for name,x in [*c.requirements().items(),*zip(('slope1','slope2'),c.slopes())]:
            collect(name,x)
        for name,m in derivative_tests(c).items():
            sums[name]=max(sums.get(name,0),m)
        for X in [-1,1]:
            for Y in ranges(Q(-1),Q(1),64):
                m=near(c,I(0,Q("0.025")),(X,Y))
                if m is None:raise ArithmeticError(("curvature",view(g),X,view(Y)))
                collect("cubic",m[0])
                collect("convex",m[1])
                passed+=int(m[0].lo>0)
                if m[0].lo<=0:
                    wants.append([view(g,8),X,view(Y,5),view(m[0],8)])
    stats=dict(segments=nseg,local_checks=nseg*128,passed=passed,
               positive_lower={k:view(I.make(x,x),9)[0] for k,x in lower.items()},
               derivative_upper={k:pretty(x,x,9)[1] for k,x in sums.items()})
    if nseg==16:
        stats["unresolved"]=wants
        assert len(wants)>0
        return stats
    if wants or min(lower.values())<=0:
        raise ArithmeticError(("unresolved",stats))
    assert sums["at_g"]<=3 and sums["at_w"]<=2
    assert sums["outer"]<=2 and sums["middle"]<=5
    pos(exact("0.025")-2*d*exact("0.035")/(G-d))
    rows=[]
    tau=I((END-GLO)**2/(8*nseg**2))
    for j in range(nseg+1):
        g=(G*(nseg-j)+I(END)*j)/nseg
        results=outer(Data(g),tau,step)
        assert results["nodes"]==2*(results["local"]+results["exterior"])-17
        assert results["local"]==3 and results["units_min"]>0
        rows.append(results)
    stats["coverage"]=rows
    stats["totals"]={k:sum(t[k] for t in rows)
                     for k in ['nodes','local','exterior','tests','points','pairs']}
    stats["smallest"]=min(t["units_min"] for t in rows)
    stats["deepest"]=max(t["depth"] for t in rows)
    return stats


def thresholds():
    pos(control(I(GLO)),-control(I(GHI)))
    return dict(g_s=[str(GLO),str(GHI)],control_left=view(control(I(GLO)),22),
                control_right=view(control(I(GHI)),22),q=view(q0,18),
                n=view(n0,18),beta=view(Data(G).beta,18),
                boundary_tail=view(Data(G).bound,15),
                costs=[dict(g=v,U=view(2*d*(x0+atanh(d/exact(v))),18))
                       for v in ["2.385","2.39","2.4","2.5","2.61"]])


def main():
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("Optional --write to regenerate the table.")
    data=dict(unit=I.unit,thresholds=thresholds(),conditioning=run(16,0))
    print("Replaying weighted count certificate",data["thresholds"]["q"],flush=True)
    for n,step in [(32,0),(48,1)]:
        row=run(n,step)
        print(n,row["passed"],row["totals"],row["smallest"],row["deepest"],flush=True)
        data[str(n)]=row
    dest=Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(dest.read_bytes())


if __name__=="__main__":
    main()
