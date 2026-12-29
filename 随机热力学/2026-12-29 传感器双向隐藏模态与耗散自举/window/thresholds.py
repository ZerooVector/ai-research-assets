"""Rigorous order threshold for two sets of counting weights."""
import sys
from fractions import Fraction as Q
from functools import lru_cache
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import count_tilt as ct
from count_tilt import (I, exact, pos, view, atanh, x0, d, s, z, r, a, b,
                        ranges, logs, e, f, left, near, endpoint, coefficients, quartic)

if not __debug__:
    raise RuntimeError("do not use -O")


def data(g, q, n):
    # Fixed independent tilt. Only use Data's parameter and row formulas.
    c = ct.Data(I(g))
    c.q = q = I(q)
    c.n = n = I(n)
    c.beta = n*c.W
    c.P = P = (c.g+q)/c.W
    c.E = c.g*P-1
    c.T = (c.g+1)*P-1+n*r
    c.D = 1+r*((x0+atanh(d/c.g))/d-P-n)
    c.C = 2*(2-c.D)
    c.L = c.E+n*(c.g-z)
    c.Y = z*c.T+r*c.L
    c.bound = 1+(P+n*(c.g+1))*c.t/(1-c.beta)
    return c


def mass(c, H, k):
    den = c.D+I.make(min(0, H.lo),min(0, H.hi))*k/(k-1)
    pos(den)
    return c.D+H-H**2/(2*(k-1)*den)


def checks(c, k, nboxes, radius, middle, outer):
    J, D = c.T, c.D
    zmin = I(outer)
    h0 = J*d*zmin+(c.q-1)*zmin**2/2
    h1 = -J*(c.g-c.W.sqrt())
    h2 = (J*d)**2/(2*(1-c.q))
    hm = I.make(min(h0.lo,h1.lo,0),min(h0.hi,h1.hi,0))
    tra = D+hm*k/(k-1)
    low = mass(c, hm,k)
    high = D+h2
    pos(c.q-d, 1-c.q, c.n, 1-c.beta, J, zmin-c.bound, D, c.C,
        tra,low,1-h2/((k-1)*D),I(radius)-2*d*I(middle)/c.u)
    upper_slope = 1-hm/((k-1)*tra)+hm**2*k/(2*(k-1)**2*tra**2)
    middle_curv=(2*d)**2*c.W/c.u**3 * (upper_slope*J*(high/low).sqrt()/2+
                                         c.n*I(Q(16,5))*c.t*zmin)
    pos(5-middle_curv)
    vals = [near(c,I(0,radius),(u,v)) for u in [-1,1]
            for v in ranges(Q(-1),Q(1),nboxes)]
    cubic = min(x[0].lo for x in vals)
    pos(I.make(cubic,cubic))
    h=J*d*I(radius)
    bot=D-h*k/(k-1)
    ratio=((D+h)/mass(c, -h,k)).sqrt()
    price=z*J**2/((k-1)*bot)*ratio
    err = c.q-c.n*c.k-z*J**2/D-price, c.q+c.n*c.k-c.Y**2/(2-D)-price
    raw = c.q-c.n*c.k-z*J**2/D-z*J**2/D/(k-1), c.q+c.n*c.k-c.Y**2/(2-D)-z*J**2/D/(k-1)
    return dict(near_cells=len(vals), cubic=view(I.make(cubic,cubic)),
                weight_low=view(low),weight_high=view(high),
                slope=view(upper_slope),middle_curvature=view(middle_curv),
                price=view(price), center=[view(t) for t in raw],
                local=[view(t) for t in err])


def covering(c,k,radius,middle,top,reverse):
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
        return A-loss,B,C+loss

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
    # Expand Q(w) around w=R*j. The quadratic remainder is least at -1/3.
    w=R*j
    curv=c.C+R*C1+e*(left+2*w)+f*((left+w)**2+2*w**2)
    if curv.lo<=0 or w.lo<left.hi:
        return None
    B3=A3+j*B2+j**2*C1+e*j**3+f*R*j**4
    grad=B2+2*j*C1+3*e*j**2+4*f*R*j**3
    margin=B3-R*grad**2/(4*curv)
    return margin,curv

def family(band,price):
    c=band
    # Let e=1/(k-1). Check all 0<=e<=min(1,Rplus D/(z J^2)).
    eu=price*c.D/(z*c.T**2)
    eta=I.make(0,min(I.unit,eu.hi))
    end=I(Q('4.3'))
    J,D=c.T,c.D
    h0=J*d*end+(c.q-1)*end**2/2
    h1=-J*(c.g-c.W.sqrt())
    h2=(J*d)**2/(2*(1-c.q))
    hm=I.make(min(h0.lo,h1.lo,0),min(h0.hi,h1.hi,0))
    den=D+hm*(1+eta)
    low=D+hm-hm**2*eta/(2*den)
    high=D+h2
    slope=1-hm*eta/den+hm**2*eta*(1+eta)/(2*den**2)
    curvature=(2*d)**2*c.W/c.u**3*(slope*J*(high/low).sqrt()/2+
                                     c.n*I(Q(16,5))*c.t*end)
    sm,sp=c.slopes()
    return eta,low,curvature,1-h2*eta/D,sm-sp,sp,den,D,J*d,(1-c.q)/(2*J*d)

def smooth(pars, band, eta, price, step, radius=Q('0.025'), mid=Q('0.035')):
    def bounds(typ):
        if typ==0:return [Q(0),radius,Q('0.1'),Q('0.4'),Q('4.3')]
        if typ==1:return [Q(0),mid,Q('0.1'),Q('0.4'),Q(1)]
        return [Q(0),Q('0.1'),Q('0.4'),Q('4.3')]
    @lru_cache(None)
    def point(i,j,x):
        c=pars[i]
        v=I(x)
        if j==1:
            u=2*d*v/band.u
            H=-band.T*d*u*(1-v)/(1+u)
        else:
            H=band.T*d*v+(band.q-1)*v**2/2
        C=band.D+H
        eff=price
        den=band.D+(1+eff)*I.make(min(0,H.lo),min(0,H.hi))
        loss=eff*H**2/2/den
        return endpoint(c,j,v),loss/(2*(C-loss).sqrt()), C.sqrt()
    @lru_cache(None)
    def pair(i,j,x,l,y):
        c=pars[i]
        u,u1,u2=point(i,j,x)
        v,v1,v2=point(i,l,y)
        A,B,C,scale=coefficients(c,u,v)
        return A-3*eta*scale-u1*v2-v1*u2,B,C-2*eta
    @lru_cache(None)
    def test(i,j,x,l,y,cost):
        A,B,C=pair(i,j,x,l,y)
        return quartic(A-I.make(cost,cost),B,C)
    def pen(j,x,h):
        return ((5 if j==1 else 2)*I(h-x)**2/8).hi
    def visit(j,x,h,l,y,t,dep):
        nonlocal nodes,leaves,local,maxdepth,minunits
        nodes+=1
        maxdepth=max(dep,maxdepth)
        if dep>42 or nodes>1000000:
            raise ValueError("not certified", j,float(x),float(h),l,float(y),float(t),dep)
        if j!=2 and l!=2 and x==y==0 and h<=bounds(j)[1] and t<=bounds(l)[1]:
            local+=1
            return
        px=pen(j,x,h)
        py=pen(l,y,t)
        val=min(test(i,j,u,l,v,px+py) for i in [0,1] for u in (x,h) for v in (y,t))
        if val>0:
            leaves+=1
            minunits=min(minunits,val)
            return
        if px>py or (px==py and not step):
            v=(x+h)/2
            visit(j,x,v,l,y,t,dep+1)
            visit(j,v,h,l,y,t,dep+1)
        else:
            v=(y+t)/2
            visit(j,x,h,l,y,v,dep+1)
            visit(j,x,h,l,v,t,dep+1)
    nodes=leaves=local=maxdepth=0
    minunits=1000*I.unit
    roots=0
    for j in range(3):
        for l in range(j,3):
            for x,h in zip(bounds(j),bounds(j)[1:]):
                for y,t in zip(bounds(l),bounds(l)[1:]):
                    roots+=1
                    visit(j,x,h,l,y,t,0)
    assert nodes==2*(leaves+local)-roots and local==3 and minunits>0
    result=dict(nodes=nodes, exterior=leaves, local=local, maxdepth=maxdepth,
                smallest_units=minunits,points=point.cache_info().currsize,
                pairs=pair.cache_info().currsize,quartics=test.cache_info().currsize)
    point.cache_clear()
    pair.cache_clear()
    test.cache_clear()
    return result


def residual(c):
    return c.q+c.n*c.k-c.Y**2/(2-c.D)


def inspect_near(c,eta,n,rad,save=False):
    floor=10**30
    floor2=floor
    count=extra=0
    fail=None
    for x in [-1,1]:
        for y in ranges(Q(-1),Q(1),n):
            result=weighted_near(c,I(0,rad),(x,y),eta)
            count+=1
            if not result or result[0].lo<=0:
                if save and fail is None:
                    fail=dict(x=x,y=view(y,9),eta=view(eta,10),
                              first=view(result[0],10) if result else None)
                boxes=[I.make(0,eta.hi//2),I.make(eta.hi//2,eta.hi)]
                results=[weighted_near(c,I(0,rad),(x,y),b0) for b0 in boxes]
                extra+=2
            else:
                results=[result]
            for v in results:
                if not v or v[0].lo<=0 or v[1].lo<=0:
                    raise ArithmeticError(("open",view(c.g),x,view(y),view(eta),view(v[0]) if v else None))
                floor=min(floor,v[0].lo)
                floor2=min(floor2,v[1].lo)
    return dict(boxes=count,split_checks=extra,min_cubic=floor,curvature=floor2,initial=fail)


def family_run(nseg,n,step,rad,mid):
    # Both g endpoints must accept every vertex of the SAME rectangle.
    output=[]
    width=(Q('2.86')-ct.GLO)/nseg
    eta_inter=I(width**2/8)
    for j in range(nseg):
        u=(ct.G*(nseg-j)+I(Q('2.86'))*j)/nseg
        v=(ct.G*(nseg-j-1)+I(Q('2.86'))*(j+1))/nseg
        c=ct.Data(I.make(u.lo,v.hi))
        pr=residual(ct.Data(v))
        eu,low,curv,slope,sd,sp,den,_,_,_=family(c,pr)
        pos(pr,low,5-curv,slope,sd,sp,den,I(rad)-2*d*I(mid)/c.u,
            *c.requirements().values(),c.q-d)
        der=ct.derivative_tests(c)
        assert der["at_g"]<=3 and der["at_w"]<=2
        ecap=I.make(eu.hi,eu.hi)
        near0=inspect_near(c,eu,n,rad,True)
        row=dict(strip=j,g=view(c.g,17),eta=eu.hi,min_mass=low.lo,
                 slope_order=sd.lo,slope_plus=sp.lo,curv=curv.hi,
                 eta_interpolation=eta_inter.hi,near=near0)
        row['edges']=smooth([ct.Data(u),ct.Data(v)],c,eta_inter,ecap,step,rad,mid)
        output.append(row)
        if j%10==0:
            print(nseg,j,"OK",flush=True)
    all_edges=[r0['edges'] for r0 in output]
    totals={k:sum(v[k] for v in all_edges) for k in ('quartics','local','exterior','nodes')}
    totals.update(near=sum(v['near']['boxes'] for v in output),
                  extra=sum(v['near']['split_checks'] for v in output),
                  min_cubic=min(v['near']['min_cubic'] for v in output),
                  min_slope_plus=min(v['slope_plus'] for v in output),
                  min_slope_margin=min(v['slope_order'] for v in output),
                  min_weight=min(v['min_mass'] for v in output),
                  max_middle=max(v['curv'] for v in output),
                  min_bernstein=min(s['smallest_units'] for s in all_edges))
    return dict(segments=nseg, directions=n, step=step, radius=str(rad),
                middle=str(mid), totals=totals, strips=output)


def constants(c):
    B=(2*c.h+c.q-1)/(1-c.beta)
    K=2*c.h-r+c.beta*r+(c.q-1)*B
    S=c.T+(c.q-1)*(c.bound-1)/c.t
    pos(K,S)
    zero=K-c.W*S
    assert zero.lo<=0<=zero.hi
    return dict(g=view(c.g,18), q=view(c.q,18),n=view(c.n,18),beta=view(c.beta,18),
                R=view((B-1)/K,18),KS=view(K*S,18),D=view(c.D,18),
                U=view(2*d*(x0+atanh(d/c.g)),18))


def sample():
    c=ct.Data(ct.G)
    sm,sp=c.slopes()
    pos(sm-sp,sp)
    leading=z*c.T**2/c.D/sp
    tests=[]
    for value in ["2.384988","2.385","2.39","2.4","2.42","2.46","2.5","2.61","2.70","2.74","2.86"]:
        c=ct.Data(exact(value))
        R=residual(c)
        pos(R)
        cost=1+z*c.T**2/(c.D*R)
        k=2*((cost.hi+2*I.unit-1)//(2*I.unit))
        pos(cost-(k-2),k-cost)
        tests.append(dict(**constants(c),threshold=view(cost,12),first_even=k))
    return dict(leading=view(leading,15),slopes=[view(x,15) for x in (sm,sp)],table=tests)


def onepoint():
    c=data(Q('2.4'),Q('.65'),Q('.05568'))
    first=(Q('0.025'),Q('0.035'),Q('4.3'))
    second=(Q('0.02'),Q('0.028'),Q('4.27'))
    rows=[checks(c,22,64,*first)]
    pos(-I(Q(rows[0]['center'][1][1])))
    for j,region in enumerate((first,second)):
        check=checks(c,24,64+32*j,*region)
        pos(*(I(Q(t[0])) for t in check["local"]))
        check['region']=list(map(str,region))
        check['cover']=covering(c,24,*region,j)
        rows.append(check)
    return dict(parameters=constants(c), tests=rows)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    data0=dict(unit=I.unit,example=onepoint(),law=sample())
    print(data0["example"],data0["law"]["leading"],flush=True)
    for par in [(96,64,0,Q(".025"),Q(".035")), (108,72,1,Q(".024"),Q(".034"))]:
        row=family_run(*par)
        data0[str(par[0])]=row
        print(row['totals'],flush=True)
    content=json.dumps(data0,indent=2)+"\n"
    dest=HERE/"threshold.json"
    if sys.argv[1:]:
        dest.write_text(content,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==content
