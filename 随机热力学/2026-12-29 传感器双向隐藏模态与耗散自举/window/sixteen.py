"""A sufficient sixteenth-order bound, d=3/5, g=12/5. No numerical optimizer."""
import json
import sys
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from pathlib import Path
from thresholds import (I, d, z, r, a, b, exact, view, pos, atanh, logs, ranges,
                        constants, data, mass, checks, endpoint, coefficients, quartic, e, f, left)

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without -O.")

k = 16
p = Q(1,15)
c = data(Q('2.4'),Q('.64154'),Q('.05601'))
D,J = c.D,c.T
A = z*J**2/D
ell = J*d/D
theta = Q('4.717093')
cap = Q('.004')
angle = Q('.065')
clip_cost = Q('.14')
fourth = 2
control = exact('.0000076')
spread = exact('.026')
radius = Q('.08')
tiny = Q('.0025')
taper = Q('0.5')


def absv(v):
    return I.make(0 if v.lo<=0<=v.hi else min(abs(v.lo),abs(v.hi)),max(abs(v.lo),abs(v.hi)))


def pospart(v):
    return I.make(max(0,v.lo),max(0,v.hi))


def logweight(H):
    u=(1+p)*H/D
    w=u/(2+u)
    return (2/(I(1)+p))*(atanh(w) if w.lo>=0 else -atanh(-w))


def exp0(v):
    assert absv(v).hi<=I(Q(1,5)).hi
    y=I(1)
    for j in range(16,0,-1):
        y=1+v*y/j
    return y+I.make(-1,1)  # (5/4)(1/5)^17/17! < 10^(-22)


def dual(a,b0):
    m=D*exp0(a)
    plus=exp0(theta*a/2)
    minus=exp0(-theta*a/2)
    sh=(plus-minus)/2
    ch=(plus+minus)/2
    l=p*b0**2-clip_cost*pospart(absv(b0)-cap)**2-fourth*b0**4
    return m*(1+l/2-2*angle*sh**2),4*angle*m*sh*ch,-m*(1+l/2+2*angle*ch**2)


def quad_add(S,v,w,fac):
    for i,x in enumerate(v):
        if not x:
            continue
        for j,y in enumerate(w):
            if y:
                S[i][j]+=fac*x*y
                S[j][i]+=fac*x*y


def ldl(S):
    n=len(S)
    piv=[]
    for r0 in range(n):
        a=S[r0][r0]
        assert a>0, (r0,a)
        piv.append(a)
        for i in range(r0+1,n):
            x=S[i][r0]/a
            for j in range(r0+1,i+1):
                S[i][j]-=x*S[j][r0]
    return min(piv)


def matrix(mi,mj,ei,ej):
    # 2(k-1) residuals, signed clipping remainder, bias error.
    dim=2*k
    S=[[Q(0)]*dim for _ in range(dim)]
    S[-1][-1]=angle
    S[-2][-2]=clip_cost
    t0=[(1-taper)*Q(2,k)+taper*Q(int(t in (1,k-1)),2) for t in range(1,k)]
    assert sum(t0[::2])==1
    slope=sum(t*x for t,x in enumerate(t0,1))*p-1
    for i,(side,mi0,scale) in enumerate(((1,mi,ei),(-1,mj,ej))):
        mu=[Q(0)]*dim
        for t in range(1,k):
            mu[i*(k-1)+t-1]=mi0*t0[t-1]/(slope+side*theta)
        mu[-2]=side
        mu[-1]=mi0*side/(slope+side*theta)
        for t in range(1,k+1):
            delta=[Q(0)]*dim
            if t>1:
                delta[(1-i)*(k-1)+t-2]=Q(1)
            if t<k:
                delta[i*(k-1)+t-1]=Q(-1)
                quad_add(S,delta,mu,(1+p-2*(t%2))*scale/dim)
            quad_add(S,delta,delta,Q('.88')/(2*dim))
    return ldl(S)


def path_checks():
    bound=I(cap)*(1+p)
    second=I(14)/15
    L=I(cap)**2*second/(2*(1-bound)**2)
    pos(control-L)
    # A single residual >= 0.10 dominates by exp(v)-1-v, even after all log losses.
    w=exact('.10')-spread
    pos(spread-(p*spread+bound/(1-bound)),
        w**2*(1-w/3)/2/(2*k)-control-p*spread**2/2)
    # For small residuals reserve .88 for the exact quadratic certificate, .04 for remainders.
    pos((1-spread)*(1-bound)*(1-exact('.10')/3)-exact('.92'),
        I(1)-p*spread/(1-p*spread)-exact('.998'),
        exact('1.002')-1/(1-p*spread))
    first=(p*p/2+p*(1+p))/(1-p*spread)
    last=1/(2*(1-spread))
    cost=((k-1)*first**2+last**2)/k/exact('.04')
    pos(fourth-cost)
    out=[]
    for mi,mj,ei,ej in product((0,1),(0,1),(Q('.998'),Q('1.002')),(Q('.998'),Q('1.002'))):
        m=matrix(mi,mj,ei,ej)
        out.append([mi,mj,str(ei),str(ej),str(m)])
    return dict(per_edge_log_cost=view(L),fourth_cost=view(cost),pivots=out)


def weighted_near(c,R,V,eta):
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
    def adjusted(x,h):
        a0=c.T*d*x
        v=a0+R*h
        low=I.make(min(v.lo,0),min(v.hi,0))*(1+eta)
        den=c.D+R*low
        loss=eta*v**2/(2*den)
        loss0=eta*a0**2/(2*c.D)
        diff=(eta*h*(2*a0+R*h)/2-loss0*low)/den
        return h-loss,diff,loss
    gx,tx,kx=adjusted(X,hx)
    gy,ty,ky=adjusted(Y,hy)
    Hd=gx-gy
    H1=c.T*d*m
    H=H1+R*(gx+gy)/2
    F3=(fx+fy)/2
    F2=c.q*(X**2+Y**2)/4+R*F3
    L2=(lx+ly)/2
    cross=ux*Y+uy*X
    K3=c.n*b*(c.t*cross+2*R*ux*uy)/2
    K2=c.n*c.k*X*Y/2+R*K3
    J0=hd**2/(8*c.D)
    sx=(c.D+R*(c.T*d*X+R*gx)).sqrt()
    sy=(c.D+R*(c.T*d*Y+R*gy)).sqrt()
    J2=(hd+R*Hd)**2/(2*(sx+sy)**2)
    J3=(Hd*(2*hd+R*Hd)/8 + J0*(R*J2/2-H))/(c.D+R*H-R2*J2/2)
    A3=F3+K3-J3-(tx+ty)/2
    B2=2*d*(F2-H2)-2*r*L2+c.n*((d*(z+c.g**2)+2*d*c.g)*X*Y+
                                    R*b*(c.t*cross+2*R*ux*uy))
    C1=-2*(H1+R*H2)+R*(F2+K2+J2+(kx+ky)/2)
    j=c.Y*m/c.C
    # Same divided differences as thresholds.py, retaining (w-w0)^2/4.
    w=R*j
    curv=c.C-I(1)/4+R*C1+e*(left+2*w)+f*((left+w)**2+2*w**2)
    pos(curv,w-left)
    B3=A3+j*B2+j**2*C1+e*j**3+f*R*j**4
    grad=B2+2*j*C1+3*e*j**2+4*f*R*j**3
    margin=B3-R*grad**2/(4*curv)
    return margin,curv


def small(boxes):
    H=I(tiny)
    beta=ell*H
    fac=1-(1+p)*beta
    bmax=exact('.36')
    log2=J*c.t/(2*D)+(1+p)*ell**2/(2*fac)
    pos(fac,I(1)-log2,bmax-ell-H,I(cap)-bmax*H)
    werr=absv(c.Y/c.C-theta*ell/2)
    pos(exact('1e-8')-werr)
    tanh2=theta/2+H*(bmax*theta/2)**3/3
    pos(exact('2.37')-tanh2)
    phi=bmax*H*theta/2
    gamma=2*angle*D*exp0(bmax*H)*((exp0(phi)+exp0(-phi))/2)**2
    retain=exact('.249')
    angle_c=gamma*retain/(retain-gamma)
    gam=p*ell**2*D
    # Variation of m*(p*b^2-2*b^4)/2 about p*A*m_-^2/2.
    err=D/2*(p*(2*ell+H+bmax*ell**2)+fourth*H*bmax**4*exp0(bmax*H))
    t=exact('2.37')
    base=exact('1e-8')
    pos(I(1)-c.Y/c.C,exact('.001')-gam*H**2)
    loss=err+gam*H+angle_c*(2*base*t+H*t**2)
    rm=c.q-c.n*c.k-(1+p)*A+gam
    rp=c.q+c.n*c.k-c.Y**2/(2-D)-p*A
    pos(rm-4*angle_c*base**2,rp-4*angle_c*base**2)
    boxes0=[weighted_near(c,I(0,tiny),(u,v),I(p)) for u in (-1,1)
            for v in ranges(Q(-1),Q(1),boxes)]
    cubic=min(s[0].lo for s in boxes0)
    curvature=min(s[1].lo for s in boxes0)
    pos(I.make(cubic,cubic)-loss)
    return dict(log_error=view(log2),tanh_error=view(tanh2),bias=view(gamma),
                bias_factor=view(angle_c),loss=view(loss),mass_error=view(err),
                rp=view(rp),rm=view(rm),old_rm=view(rm-gam),
                cubic_units=cubic,curvature_units=curvature,boxes=len(boxes0))


def center_point(x):
    if x.lo>=0:
        return endpoint(c,0,x)
    assert x.hi<=0
    return endpoint(c,1,-x*c.u/(2*d))


def middle_curvature():
    from count_tilt import Jet
    # Derivatives in one physical endpoint x. The other lies in [-radius,radius].
    v=I(-radius,radius)
    rest=c.t*I(0,radius)**2/2
    ui=Jet(d*v+I(0,Q(rest.hi,I.unit)))
    vi=Jet(c.g*v+I(0,Q(rest.hi,I.unit)))
    step=I(0,radius)
    low=J*(-d*I(radius)+c.t*I(radius)**2/(2*(1+I(radius))))
    high=J*d*I(radius)+(c.q-1)*I(radius)**2/2
    pos(J*d+(c.q-1)*step,d-c.t*(2*step+step**2)/2,
        1-d-c.t*step)
    low_log=logweight(low)
    high_log=logweight(high)
    pos(spread-(high_log-low_log)/2,exact('.028')-high_log,low_log+exact('.028'))
    out=[]
    ex=I.make(low_log.lo,high_log.hi)
    chi=I.make(-spread.hi,spread.hi)

    def ej(t):
        y=exp0(t.v)
        return Jet(y,y*t.d,y*(t.dd+t.d**2))

    def maximum(A,B,C):
        result=-1000*I.unit
        for w in ranges(Q(-1,3),Q(1),24):
            result=max(result,(A.dd+w*(B.dd+w*C.dd)).hi)
        return result

    for side,ra,rb in [(-1,-radius,0),(1,0,radius)]:
        mx=-1000*I.unit
        for x in ranges(Q(ra),Q(rb),16):
            u=Jet(x,1)
            T=Jet(1)-u
            base=u*d
            if side<0:
                U=u*u*c.t/(T*2)
                N=Jet(I(0,radius**2),x/(1-x),1/(1-x)**2)
                F=u*u*(c.q-d)/(T*2)+N*d
                H=(base+U)*J
                L=u*c.L+U*(c.P+c.n*a)-N
            else:
                F=u*u*c.q/2
                U=Jet(0)
                H=base*J+u*u*(c.q-1)/2
                L=u*c.L
            z1=base+U
            z2=u*c.g+U
            ii=z1*ui+z2*vi
            jj=z1*vi+z2*ui
            F0=(F+(ii+jj*d)*c.n)/2
            A0=F0-H/2
            B1=(F-H)*d-L*r+(ii*d+jj)*c.n
            C2=A0
            den=D+(1+p)*H.v
            al=Jet(ex,H.d/(2*den),(H.dd/den-(1+p)*(H.d/den)**2)/2)
            M=ej(al)*D
            term_p=ej(al*(1+theta))*D
            term_m=ej(al*(1-theta))*D
            r0=Jet(chi,al.d,al.dd)
            for q0 in [-1,0,1]:
                add=r0*r0*p-r0*r0*r0*r0*fourth
                if q0:
                    dif=r0-cap*q0
                    add=add-dif*dif*clip_cost
                term=M*(add/2+1+angle)
                sym=(term_p+term_m)*(angle/2)
                anti=(term_p-term_m)*angle
                mx=max(mx,maximum(A0+term-sym,B1+anti,C2-term-sym))
        out.append(mx)
    assert out[0]<I.unit and out[1]*2<3*I.unit
    return dict(low=view(low_log),high=view(high_log),max_dd=out)


def far(c,k,radius,middle,top,reverse):
    def bounds(typ):
        if typ==0:
            return [Q(0),radius,top]
        if typ==1:
            return [Q(0),middle,Q(1)]
        return [Q(0),top]

    @lru_cache(None)
    def point(j,x):
        ori=endpoint(c,j,I(x))
        return ori, mass(c,ori[0],k).sqrt()

    @lru_cache(None)
    def pair(j,x,l,y):
        a,u=point(j,x)
        b,v=point(l,y)
        A,B,C,_=coefficients(c,a,b)
        loss = a[-1]*b[-1]-u*v
        return A-loss-u*v*control,B,C+loss+u*v*control

    @lru_cache(None)
    def test(j,x,l,y,cost):
        A,B,C=pair(j,x,l,y)
        return quartic(A-I.make(cost,cost),B,C)

    def pen(j,x,h):
        return ((5 if j==1 else 2)*I(h-x)**2/8).hi

    def visit(j,x,h,l,y,t,dep):
        nonlocal nodes,leaves,local,maxdepth,minunits
        nodes+=1
        maxdepth=max(dep,maxdepth)
        if dep>55 or nodes>1000000:
            raise ValueError("not certified", j,float(x),float(h),l,float(y),float(t),dep)
        if j!=2 and l!=2 and x==y==0 and h<=bounds(j)[1] and t<=bounds(l)[1]:
            local+=1
            return
        px=pen(j,x,h)
        py=pen(l,y,t)
        val=min(test(j,u,l,v,px+py) for u in (x,h) for v in (y,t))
        if val>0:
            leaves+=1
            minunits=min(minunits,val)
            return
        if px>py or (px==py and not reverse):
            v=(x+h)/2
            visit(j,x,v,l,y,t,dep+1)
            visit(j,v,h,l,y,t,dep+1)
        else:
            v=(y+t)/2
            visit(j,x,h,l,y,v,dep+1)
            visit(j,x,h,l,v,t,dep+1)

    nodes=leaves=local=maxdepth=0
    minunits=1000*I.unit
    for j in range(3):
        for l in range(j,3):
            for x,h in zip(bounds(j),bounds(j)[1:]):
                for y,t in zip(bounds(l),bounds(l)[1:]):
                    visit(j,x,h,l,y,t,0)
    assert nodes==2*(leaves+local)-17 and local==3 and minunits>0
    result=dict(nodes=nodes, exterior=leaves, local=local, maxdepth=maxdepth,
                smallest_units=minunits,points=point.cache_info().currsize,
                pairs=pair.cache_info().currsize,quartics=test.cache_info().currsize)
    point.cache_clear()
    pair.cache_clear()
    test.cache_clear()
    return result


def annulus(cut,reverse):
    assert cut<=tiny
    def bounds(side):
        return [Q(0),cut,radius] if side==0 else [-radius,-cut,Q(0)]

    @lru_cache(None)
    def point(x):
        A0=center_point(I(x))
        return A0,logweight(A0[0]) if x else I(0)

    @lru_cache(None)
    def pair(x,y):
        r1,h1=point(x)
        r2,h2=point(y)
        t1,t2,t3,_=coefficients(c,r1,r2)
        sub=r1[-1]*r2[-1]
        q1,q2,q3=dual((h1+h2)/2,(h1-h2)/2)
        return t1-sub+q1,t2+q2,t3+sub+q3

    @lru_cache(None)
    def test(x,y,cost):
        A0,B1,C2=pair(x,y)
        return quartic(A0-I.make(cost,cost),B1,C2)

    def pen(x,h):
        return ((I(1) if h<=0 else exact('1.5'))*I(h-x)**2/8).hi

    def visit(x,h,y,t,dep):
        nonlocal nodes,leaves,local,maxdepth,minunits
        nodes+=1
        maxdepth=max(dep,maxdepth)
        if dep>56 or nodes>1000000:
            raise ValueError("not certified",float(x),float(h),float(y),float(t),dep)
        if max(abs(x),abs(h),abs(y),abs(t))<=cut:
            local+=1
            return
        px=pen(x,h)
        py=pen(y,t)
        val=min(test(u,v,px+py) if u<=v else test(v,u,px+py)
                for u in (x,h) for v in (y,t))
        if val>0:
            leaves+=1
            minunits=min(minunits,val)
            return
        if px>py or (px==py and not reverse):
            v=(x+h)/2
            visit(x,v,y,t,dep+1)
            visit(v,h,y,t,dep+1)
        else:
            v=(y+t)/2
            visit(x,h,y,v,dep+1)
            visit(x,h,v,t,dep+1)

    nodes=leaves=local=maxdepth=0
    minunits=1000*I.unit
    for j in range(2):
        for l in range(j,2):
            for x,h in zip(bounds(j),bounds(j)[1:]):
                for y,t in zip(bounds(l),bounds(l)[1:]):
                    visit(x,h,y,t,0)
    assert nodes==2*(leaves+local)-12 and local==3 and minunits>0
    result=dict(nodes=nodes, exterior=leaves, local=local, maxdepth=maxdepth,
                smallest_units=minunits,points=point.cache_info().currsize,
                pairs=pair.cache_info().currsize,quartics=test.cache_info().currsize)
    point.cache_clear()
    pair.cache_clear()
    test.cache_clear()
    return result


def run():
    path=path_checks()
    middle=middle_curvature()
    runs=[]
    for j,(nb,ct0,rad,outer) in enumerate([
            (112,tiny,radius,Q('4.25')),
            (146,Q('.002'),Q('.078'),Q('4.27'))]):
        assert 0<ct0<=tiny<rad<=radius
        # The old negative local result is expected for the uncorrected certificate.
        old=checks(c,k,nb,tiny,tiny,outer)
        assert Q(old["center"][0][1])<0
        nr=small(nb)
        band=annulus(ct0,j)
        edge=far(c,k,rad,rad*Q(3,2),outer,j)
        runs.append(dict(cut=str(ct0),far_from=str(rad),outer=str(outer),
                         old=old,center=nr,middle=band,exterior=edge))
    return dict(unit=I.unit,params=constants(c),lambda_=view(c.q-1),
                price=view(2*D/k),order=k,path=path,curvature=middle,runs=runs)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    record=run()
    dest=HERE/"sixteen.json"
    out=json.dumps(record,indent=2)+"\n"
    if sys.argv[1:]:
        dest.write_text(out,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==out
    print("sixteen",len(record["path"]["pivots"]),"rational matrices",
          sum(t[x]["quartics"] for t in record["runs"] for x in ("middle","exterior")),"quartics")
