"""Exact algebra and eight-state witnesses for the local comparison."""
from verify import F, log_bounds, pretty, emit
from asym_check import checkcase
from itertools import product


def controls(d,g):
    z,w = 1-d*d,g*g-d*d
    A = [x/2 for x in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    m = [z*(a/d-g/w) for a in A]
    assert min(m)>0
    return [x*x+4*d*d*(1+g)*(g+d*d)/(w*w) for x in m]


def loss(d,g,k,A,e,f,j,n,m):
    x,y,u,v = 1+d*e,1-d*e,g-d*e,g+d*e
    a,b = x*f,y*j
    xi = ((u-k)*a-n)/(2*d*e)
    ze = (m-(v-k)*b)/(2*d*e)
    return ((f-j)**2/2+g*(xi/u-ze/v)**2+(a-b+xi-ze)**2/k
            +(A/d+1/(x*y)+k/(u*v))*a*b+(a*m+b*n)/(u*v))


def reduced(d,g,k,A,e,f,j,p):
    x,y,u,v = 1+d*e,1-d*e,g-d*e,g+d*e
    Z = x*f/u+y*j/v
    n = (f*f+j*j)/2+x*y*(A/d-1/v)*f*j+d*e*(y*j/v)**2
    m = (f*f+j*j)/2+x*y*(A/d-1/u)*f*j-d*e*(x*f/u)**2
    assert n-m==d*e*Z**2
    extra = g*(p*u+(1-p)*v)**2/(p*u**2+(1-p)*v**2+g*k)*Z**2
    return p*n+(1-p)*m+extra


def pair(d,g,k,A,angle,vector):
    c,s = angle
    f,t,j,r = vector
    def Q(a,b):
        return (loss(d,g,k,A,-1,f,j,c*a,-s*b)
                +loss(d,g,k,A,1,t,r,s*a,c*b))
    base = Q(0,0)
    assert Q(1,1)==Q(1,0)+Q(0,1)-base
    ans = base
    for rt,lt in ((Q(1,0),Q(-1,0)),(Q(0,1),Q(0,-1))):
        quad = (rt+lt)/2-base
        assert quad>0
        ans -= (rt-lt)**2/(16*quad)
    pp = (c/(g+d))**2
    mm = (s/(g-d))**2
    p = pp/(pp+mm)
    assert ans==reduced(d,g,k,A,-1,f,j,p)+reduced(d,g,k,A,1,t,r,1-p)
    return p,ans


def algebra():
    basis = [[F(i==j) for j in range(4)] for i in range(4)]
    vectors = basis+[[a+b for a,b in zip(x,y)] for i,x in enumerate(basis) for y in basis[:i]]
    ds = [F(1,10),F(3,5),F(4,5),F(999,1000)]
    gs = [F(11,5),F(477,200),F(12,5),F(19,6)]
    speeds = [(F(1,8),F(35)),(F(1),F(4,15)),(F(10000),F(1,10000))]
    angles = [(F(i),F(j)) for i,j in [(1,0),(0,1),(1,1),(-3,4),(10,1),(1,-9)]]
    count = 0
    for d,g,(k,l),(c,s),v,A in product(ds,gs,speeds,angles,vectors,[F(0),F(7,6)]):
        p,V = pair(d,g,k,A,(c,s),v)
        f,t,j,r = v
        q,H = pair(d,g,l,A,(s/(1+d),c/(1-d)),[-t,-f,-r,-j])
        assert p<=1-q
        z,w = 1-d*d,g*g-d*d
        m = z*(A/d-g/w)
        B = m*m+4*d*d*(1+g)*(g+d*d)/(w*w)
        def unidirectional(f,j):
            return (f+m*j)**2+(1-B)*j*j
        rhs = (p*unidirectional(f,j)+(1-p)*unidirectional(j,f)
               +q*unidirectional(t,r)+(1-q)*unidirectional(r,t))
        assert V+H>rhs
        count += 1
    return dict(d=ds,g=gs,speeds=speeds,angles=angles,vectors=vectors,
                A=[F(0),F(7,6)],two_sign_tests=count)


def witness():
    d = F(3,5)
    direction = [-51064,51064,-8912,8912,20838,-5955297,2277,-5953798,0,
                 618358,0,0,0,2372092,-89050,0,0,0,4802478]
    cs = [F(1,100),F(1)]
    rows = []
    for g in [F(11,5),F(477,200),F(12,5)]:
        B = controls(d,g)
        half = F(1,2)
        k = 100+1+g
        base = [1-d,1-d,1+d,1+d]+[half]*4+[F(0)]+[F(0),k,k,F(0),F(0)]*2
        for num in [0,1,10,40,80,160,240,300,500]:
            step = F(num,1000)
            u = [x+step*F(t,10**7) for x,t in zip(base,direction,strict=True)]
            res = checkcase(u,g,cs)
            assert res["feasible"]
            if not step:
                assert res["fwd"]==res["rev"]==[2,2] and res["sigma"]==res["U"]
            else:
                assert res["fwd"]==res["rev"]==[3,3]
                lo,hi = map(F,res["U_minus_sigma"])
                if g==F(11,5) and num<=160:
                    assert lo>0 and B[0]>1
                else:
                    assert hi<0
                    if g!=F(11,5):
                        assert B[1]<1
            rows.append(dict(step=step,parameters=u,B=pretty(*B),**res))
    return dict(contrast=cs,speed=100,direction=[F(t,10**7) for t in direction],rows=rows)


if __name__=="__main__":
    data = dict(algebra=algebra(),witness=witness())
    print(data["algebra"]["two_sign_tests"],"quadratic comparisons")
    print(len(data["witness"]["rows"]),"exact chains")
    emit("local_check.json",data)
