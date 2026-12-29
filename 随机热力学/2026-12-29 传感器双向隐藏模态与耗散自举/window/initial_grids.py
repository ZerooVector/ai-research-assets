"""Initial separate-grid diagnostic. Not part of the sign certificate."""
from thresholds import I, Q, endpoint, coefficients, quartic, lru_cache, ct, d, family, residual


def old_cover(c, band, eta, price, step, radius=Q('0.025'), mid=Q('0.035')):
    def bounds(typ):
        if typ==0:return [Q(0),radius,Q('0.1'),Q('0.4'),Q('4.3')]
        if typ==1:return [Q(0),mid,Q('0.1'),Q('0.4'),Q(1)]
        return [Q(0),Q('0.1'),Q('0.4'),Q('4.3')]
    @lru_cache(None)
    def point(j,x):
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
    def pair(j,x,l,y):
        u,u1,u2=point(j,x)
        v,v1,v2=point(l,y)
        A,B,C,scale=coefficients(c,u,v)
        return A-3*eta*scale-u1*v2-v1*u2,B,C-2*eta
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
        if dep>42 or nodes>1000000:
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



if __name__=="__main__":
    if not __debug__:
        raise ValueError("run without -O")
    for n in (96,108):
        step=int(n==108)
        rad=Q('.024') if step else Q('.025')
        mid=Q('.034') if step else Q('.035')
        tot=0
        for j in range(n):
            u=(ct.G*(n-j)+I(Q("2.86"))*j)/n
            v=(ct.G*(n-j-1)+I(Q("2.86"))*(j+1))/n
            band=ct.Data(I.make(u.lo,v.hi))
            eta=family(band,residual(ct.Data(v)))[0]
            ecap=I.make(eta.hi,eta.hi)
            cost=I((Q("2.86")-ct.GLO)**2/(8*n*n))
            for pt in (u,v):
                tot+=old_cover(ct.Data(pt),band,cost,ecap,step,rad,mid)["quartics"]
        print(n,tot,"separate tests, diagnostics only")
