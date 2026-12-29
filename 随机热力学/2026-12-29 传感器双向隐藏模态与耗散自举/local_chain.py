"""Rational implementation of the near-reference descent from Section 7."""
from verify import F, col, trans, mv, mm, diag, inv, prod, pretty, log_bounds, emit
from verify import verify, cost_pairs
from local_check import controls


def setup(d,g,k):
    z,w = 1-d*d,g*g-d*d
    lo,hi = log_bounds((1+d)*(g+d)/((1-d)*(g-d)))
    m = sorted(z*(x/(2*d)-g/w) for x in [lo,hi])
    f = -F(round(m[0]*10**13),10**13)
    j = F(1)
    predicted = [f*f+2*x*f*j+(1-4*d*d*(1+g)*(g+d*d)/w**2)*j*j for x in m]
    amplitudes = []
    for sign in [1,-1]:
        x,y,u,v = 1-sign*d,1+sign*d,g+sign*d,g-sign*d
        Z = sign*(x*f/u+y*j/v)
        N = -(g*k-w)*u*(u+k)*Z/(u*u+g*k)
        amplitudes.append(N)
        predicted = [x+g*u*u*Z**2/(u*u+g*k) for x in predicted]
    return f,j,amplitudes,sorted(x/4 for x in predicted)


def chain(d,g,k,eps,params):
    f,j,N,limits = params
    a,b,z,h = 1-d,1+d,1-d*d,1+g
    t = [a*(1+eps*f),a*(1-eps*f),b,b]
    y = [z/w for w in t]
    half = F(1,2)
    w = half*(1+eps*(f+j))
    q12 = (1-a)/(w*y[0]+(1-w)*y[1]-a)
    p,q = [F(1,4)]*4,[w*q12,(1-w)*q12,(1-q12)/2,(1-q12)/2]
    # Use a/t rather than s/t for the negative sign and rescale delta.
    c = [q[i]*a/t[i] for i in range(4)]
    bias = mv(inv([[sum(v[:2]),sum(v[2:])] for v in [p,c]]),[0,c[0]-c[1]])
    n = [r-bias[i//2] for i,r in enumerate([1,-1,0,0])]
    m = [val*a/x for val,x in zip(n,t)]
    T = []
    v0 = list(map(F,[0,0,1,-1]))
    for x,n0,N0 in zip([t,y],[n,m],N,strict=True):
        B = trans([col(4),x,n0,v0])
        images = trans([[-r for r in x],
                        [2*h*(1-r)-z+eps*N0*u for r,u in zip(x,n0)],
                        [-(h+k)*u for u in n0],
                        [-(h+k)*u+eps**2*(r-1) for u,r in zip(v0,x)]])
        T.append(mm(images,inv(B)))
    return T,[diag(t),diag(y)],[p,q]


def run(d,g,k,eps,params):
    T,P,pi = chain(d,g,k,eps,params)
    edges = [(pi[0][i]*P[0][i][i],pi[1][i]*P[1][i][i]) for i in range(4)]
    edges.extend((p[i]*t[i][j],p[j]*t[j][i]) for t,p in zip(T,pi)
                 for i in range(4) for j in range(i))
    margin = min(min(e) for e in edges)
    out = dict(step=eps,min_flow=pretty(margin,margin,18))
    if margin<=0:
        return dict(**out,feasible=False)
    test = verify(T,P,pi,d,g)
    assert test["fwd"]==test["rev"]==[3,3]
    lo,hi = cost_pairs(edges)
    u,v = [d*r for r in log_bounds((1+d)*(g+d)/((1-d)*(g-d)))]
    diff = [u-hi,v-lo]
    return dict(**out,feasible=True,saving=pretty(*diff,25),
                saving_per_step2=pretty(*(x/eps**2 for x in diff),16),**test)


def experiment(d,g,k,powers):
    prm = setup(d,g,k)
    rows = [run(d,g,k,F(1,10**r),prm) for r in powers]
    return dict(d=d,g=g,k=k,B=pretty(*controls(d,g)),F=prm[0],J=prm[1],N=prm[2],
                predicted_saving_per_step2=pretty(-prm[3][1],-prm[3][0],16),rows=rows)


def collect():
    return [experiment(d,g,F(k),range(1,m+1)) for d,g,k,m in [
        (F(5,13),F(2),1000,6),(F(4,5),F(11,5),100,6),(F(3,5),F(11,5),100,6),
        (F(3,5),F('2.384'),10**4,7),(F(3,5),F('2.38498'),10**6,8),
        (F(3,5),F('2.38498'),10**7,8),(F(3,5),F('2.385'),10**7,8)]]


if __name__=="__main__":
    data = collect()
    assert sum(r["feasible"] for a in data for r in a["rows"])==24
    for a in data:
        goal = a["predicted_saving_per_step2"]
        rows = [r for r in a["rows"] if r["feasible"]]
        assert rows and all(F(r["saving"][0])*F(goal[0])>0 and
                            F(r["saving"][1])*F(goal[1])>0 for r in rows)
        assert abs(F(rows[-1]["saving_per_step2"][0])-F(goal[0])) < F(1,10**8)
    assert F(data[5]["rows"][-2]["saving"][0])>F("8.4465e-21")
    assert F(data[6]["rows"][-2]["saving"][1])<-F("1.7019e-20")
    for a in data:
        print(a["g"],a["k"],a["predicted_saving_per_step2"])
        for r in a["rows"]:
            print(" ",r["step"],r.get("saving_per_step2"),r.get("saving"))
    emit("local_chain.json",data)
