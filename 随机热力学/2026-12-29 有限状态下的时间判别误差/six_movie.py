"""A finite-movie test of the six-site short-time optimizer. No trajectory sampling."""
from collections import defaultdict
import json
from arith import ROOT,F,S,W,shown,exp_range,emit
from four import tanh
from ring_check import exact_ring


def experiment(edges,weights,y,x,cut,grid):
    mlo,mhi = tanh(F(1))
    d = mlo+1-mhi*mhi
    ticks = [round(grid*d*v/2) for v in y]
    unit = x/grid
    n = max(max(e) for e in edges)+1
    assert all(sum(w for w,(i,j) in zip(weights,edges) if i==v)==
               sum(w for w,(i,j) in zip(weights,edges) if j==v) for v in range(n))
    def residual(a):
        u = v = F(0)
        for w,t in zip(weights,ticks):
            eta = 1+a+unit*t
            l,h = tanh(eta)
            u += w*(eta-mhi/l)
            v += w*(eta-mlo/h)
        return u,v
    lo,hi = F(-1,8),F(1,8)
    assert residual(lo)[1]<0<residual(hi)[0]
    for _ in range(68):
        z = (lo+hi)/2
        a,b = residual(z)
        if b<0:
            lo=z
        elif a>0:
            hi=z
        else:
            break
    assert residual(lo)[1]<0<residual(hi)[0] and hi-lo<F(1,10**19)
    rows = [[] for i in range(n)]
    for (i,j),w,t in zip(edges,weights,ticks):
        u,v = tanh(1+lo+unit*t)[0],tanh(1+hi+unit*t)[1]
        assert 0<u<v<1
        for start,end,sgn in [(i,j,1),(j,i,-1)]:
            rows[start].append([end,sgn,sgn*t,w*(1/v+sgn),w*(1/u+sgn)])
    den = [sum(e[-1] for e in row) for row in rows]
    lower = [sum(e[-2] for e in row) for row in rows]
    pi = [a*S//sum(den) for a in lower]
    trans = [[(j,s,t,f*S//p) for j,s,t,f,_ in row] for p,row in zip(den,rows)]
    assert sum(pi)<=S and min(pi)>0
    assert all(sum(e[3] for e in row)<=S and min(e[3] for e in row)>0 for row in trans)
    cur = {(i,0,0):a*exp_range(-x)[0]//S for i,a in enumerate(pi)}
    total = neg = ties = amb = 0
    bins = []
    counts = []
    for k in range(cut+1):
        nex = defaultdict(int)
        e0 = e1 = e2 = e3 = 0
        for (i,b,t),prob in cur.items():
            e0 += prob
            if b==0:
                if t==0:
                    e1 += prob
                if t<0:
                    e2 += prob
            elif abs(t)*unit<abs(b)*(1+lo):
                if b<0:
                    e2 += prob
            else:
                L,H = sorted((b*(1+lo)+unit*t,b*(1+hi)+unit*t))
                if H<0:
                    e2 += prob
                elif L<=0:
                    e3 += prob
            if k<cut:
                for j,s,a,g in trans[i]:
                    nex[j,b+s,t+a] += prob*g
        bins.append(len(cur))
        counts.append([e0,e1,e2,e3])
        total += e0
        ties += e1
        neg += e2
        amb += e3
        scale = (k+1)*x.denominator*S
        cur = {j:v*x.numerator//scale for j,v in nex.items() if v*x.numerator>=scale}
    loss = S-total+amb
    assert 0<=loss<10**12 and amb==0
    low = F(2*neg+ties,2*S)
    high = low+F(loss,S)
    ref = exact_ring(x,1,[(1,W)],cut)
    A = F(2*ref["negative_floor"]+ref["tie_floor"],2*S)
    B = A+F(ref["missing_units"],S)
    c0 = (1-mhi*mhi)*(1+mlo-mhi*mhi)/48
    c1 = (1-mlo*mlo)*(1+mhi-mlo*mlo)/48
    assert A>high
    return dict(x=x,grid=grid,cut=cut,offset_ticks=ticks,common_shift=[lo,hi],stationary_floor=pi,
                transitions=trans,all_counts=counts,bins=bins,error_units=loss,
                probability=shown(low,high,19),homogeneous=shown(A,B,19),
                scaled=shown(2*(A-high)/(c1*x**3),2*(B-low)/(c0*x**3),10))


def run():
    fit = json.loads((ROOT/"six.json").read_bytes())["optimum"]
    net = fit["ordered_pairs"],list(map(F,fit["weights"])),list(map(F,fit["centered_quantiles"]))
    test = json.loads((ROOT/"short_check.json").read_bytes())
    cases = []
    for i,cut in [(3,12),(5,10),(7,8),(9,7),(12,6),(14,5)]:
        x = F(1,2**i)
        row = experiment(*net,x,cut,1024)
        if i in [3,5]:
            lower = next(r["lower"] for r in test if F(r["lower"]["x"])==x)
            L = F(next(t for t in lower["rows"] if t["N"]==5)["error_floor"])
            a,b = map(F,lower["interval_probability"])
            U = F(row["probability"][1])
            assert U-a<L-b
            row["threshold"] = [shown(U-a,U-a,16)[1],shown(L-b,L-b,16)[0]]
            assert F(row["threshold"][0])<F(row["threshold"][1])
        print(i,row["probability"],row["scaled"],row.get("threshold"),max(row["bins"]),flush=True)
        cases.append(row)
    return dict(units=S,rows=cases)


if __name__=="__main__":
    emit("six_movie.json",run())
