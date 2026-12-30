"""Direct uniformization of nonuniform clocks, v=1, high-precision integer enclosures."""
from collections import defaultdict
from arith import ROOT,F,emit,shown,ceil
from fourth import anchor,features, Iv
import json

S = 10**65
G = 10**30


def exp_n(z):
    # Positive Taylor series, with fixed-point intervals and geometric tail.
    assert 0<=z<=3
    a = z.numerator
    b = z.denominator
    x = y = u = v = S
    for i in range(1,101):
        x = (x*a)//(b*i)
        y = -((-y*a)//(b*i))
        u += x
        v += y
    assert y<=2
    return Iv(F(u,S),F(v+1,S))


def tanh_n(t):
    z = exp_n(2*t)
    return Iv((z.l-1)/(z.l+1),(z.r-1)/(z.r+1))


def params(es,w,y,x,sgn):
    u = tanh_n(F(1))
    d = u+1-u**2
    lam = (1-u**2)*d/(2*u)
    p,a,z,m,*_ = features(es,w,y)
    slope = [-lam.mid()*(sgn*b+c-2*m)/2 for b,c in zip(a,z)]
    slope = [F(round(f*G),G) for f in slope]
    slope[-1] = -sum(v*q for q,v in zip(p[:-1],slope[:-1]))/p[-1]
    alt = [q*(1+x*v) for q,v in zip(p,slope)]
    assert min(alt)>0 and sum(alt)==1
    ticks = [sgn*round(v*G*d.mid()/2) for v in y]
    by_tick = defaultdict(F)
    for k,g in zip(ticks,w):
        by_tick[k] += g
    assert len(by_tick)=={4:4,6:9,8:16}[len(p)]
    def fn(t):
        f = Iv(0)
        for k,g in by_tick.items():
            h = 1+t+x*k/G
            f += g*(h-u/tanh_n(h))
        return f
    lo,hi = -x,x
    assert fn(lo).r<0<fn(hi).l
    for _ in range(170):
        mid = (lo+hi)/2
        r = fn(mid)
        if r.l>0:
            hi = mid
        elif r.r<0:
            lo = mid
        else:
            break
    assert fn(lo).r<0<fn(hi).l and hi-lo<F(1,10**51)
    # Traffic is proportional to w*coth(t). The difference of the two
    # oriented raw flows is exactly w in the unnormalized clock.
    raw = []
    den = Iv(0)
    traffic = [Iv(0) for _ in p]
    for e,k,b in zip(es,ticks,w):
        t = Iv(tanh_n(1+lo+x*k/G).l,tanh_n(1+hi+x*k/G).r)
        v = b/t
        den += v
        raw.append(((v+b)/2,(v-b)/2))
        for i in e:
            traffic[i] += v/2
    fixed = [v/den for v in traffic]
    tuned = list(map(Iv,alt))
    rows = [[] for _ in p]
    for (i,j),k,(positive,negative) in zip(es,ticks,raw):
        rows[i].append((j,1,k,positive/den))
        rows[j].append((i,-1,-k,negative/den))
    return [lo,hi],ticks,rows,fixed,tuned


def simulate(x,cut,rows,mass,shift):
    r = x*(1+x)
    init = [(z.l*S)//1 for z in mass]
    trans = []
    for i,t in enumerate(rows):
        probs = [f/mass[i]/(1+x) for j,s,k,f in t]
        rest = 1-sum(probs)
        assert rest.l>0
        tr = [(j,s,k,(p.l*S)//1) for (j,s,k,f),p in zip(t,probs)]
        tr.append((i,0,0,(rest.l*S)//1))
        assert sum(v for _,_,_,v in tr)<=S
        trans.append(tr)
    c = (S/exp_n(r).r)//1
    cur = {(i,0,0):v*c//S for i,v in enumerate(init)}
    total = neg = ties = 0
    log = []
    a,b = r.numerator,r.denominator
    for j in range(cut+1):
        nxt = defaultdict(int)
        s0 = s1 = s2 = 0
        for (k,h,t),v in cur.items():
            s0 += v
            if not h:
                if not t:
                    s1 += v
                elif t<0:
                    s2 += v
            else:
                # Checked uniformly in every reachable word at this depth.
                assert abs(t)*x.numerator*2<G*x.denominator and shift[0]>-F(1,2)
                if h<0:
                    s2 += v
            if j<cut:
                for end,o,u,prob in trans[k]:
                    nxt[end,h+o,t+u] += v*prob
        log.append([len(cur),s0,s1,s2])
        total += s0
        neg += s2
        ties += s1
        cur = {z:(v*a)//(S*(j+1)*b) for z,v in nxt.items()}
    tail = S-total
    assert 0<=tail and F(tail,S)<F(1,10**12)*x**4
    V = Iv(1-F(2*neg+ties+2*tail,S),1-F(2*neg+ties,S))
    return V,dict(initial_floor=init,transitions=trans,path_log=log,missing_units=tail,
                  error=((1-V)/2).show(50))


def hom(x,cut):
    u = tanh_n(F(1))
    return simulate(x,cut,[[(0,1,0,(1+u)/2),(0,-1,0,(1-u)/2)]],[Iv(1)],[0,0])

def audit(n,r,j,cut):
    x = F(1,2**j)
    es,w,y,_,_ = anchor(n)
    u = tanh_n(F(1))
    c = (1-u*u)*(1+u-u*u)/48
    R = Iv(*map(F,r["score"]))
    baseline,base = hom(x,cut)
    answers = {}
    for s in (1,-1):
        sh,ticks,net,fixed,tuned = params(es,w,y,x,s)
        row = dict(common_shift=sh,ticks=ticks)
        results = []
        for clock,pi in (("equal",fixed),("tuned",tuned)):
            V,obs = simulate(x,cut,net,pi,sh)
            Q = ((V-baseline)/(c*x**3)-R)/x
            obs["observed_fourth"] = Q.show(13)
            obs["target"] = r["v_one"][str(s)][clock]
            obs["deviation"] = (Q-Iv(*map(F,obs["target"]))).show(14)
            row[clock] = obs
            results.append(Q)
        diff = results[1]-results[0]
        row["gain"] = diff.show(14)
        answers[str(s)] = row
        print(n,j,s,row["tuned"]["observed_fourth"],row["gain"],
              row["tuned"]["deviation"],flush=True)
    return dict(N=n,x=x,cut=cut,clock=x*(1+x),homogeneous=base,choices=answers)


def run():
    data = json.loads((ROOT/"fourth.json").read_bytes())
    tests = []
    for r in data["even"]:
        for j,cut in [(9,8),(15,7),(21,6),(27,5)]:
            tests.append(audit(r["N"],r,j,cut))
    return dict(probability_grid=S,offset_grid=G,trials=tests)


if __name__=="__main__":
    emit("fourth_movie.json",run())
