"""Global and degree-dependent lower bounds. Uses only the upstream data files."""
import csv
from arith import F, S, W, ROOT, UPSTREAM, emit, exp_range, grid, overlap, shown, h, ceil


def upstream(x):
    index = []
    with (UPSTREAM/"strengths.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if F(r["mean_jump_count"])==x:
                i = F(r["half_jump_entropy"])*1024
                assert i.denominator==1
                index.append((int(i),round(F(r["probability_mass"])*W)))
    assert index==sorted(index) and len(set(i for i,w in index))==len(index)>0
    i,w = index[-1]
    index[-1] = (i,w+W-sum(v for _,v in index))
    return index


def discretize(atoms,u):
    """Lower bound for the length of each constant interval of the CDF."""
    lengths = []
    values = [0]
    left = 0
    for i,w in atoms:
        lengths.append(u[i][0]-left)
        values.append(values[-1]+w)
        left = u[i][1]
    lengths.append(S-left)
    assert values[-1]==W and min(lengths)>0
    return lengths,values


def stair(lengths,values,nmax):
    # Exact rational downward rounding of within-group variance to units 1/S.
    # The target is the CDF on a single half, before multiplying by x/2.
    n = len(values)
    assert nmax<n and values[0]==0 and values[-1]==W
    c0,c1,c2 = [0],[0],[0]
    for a,b in zip(lengths,values,strict=True):
        c0.append(c0[-1]+a)
        c1.append(c1[-1]+a*b)
        c2.append(c2[-1]+a*b*b)
    costs = []
    for j in range(1,n+1):
        row = []
        for i in range(j):
            den = c0[j]-c0[i]
            val = ((c2[j]-c2[i])*den-(c1[j]-c1[i])**2)//(den*W*W)
            assert val>=0
            row.append(val)
        costs.append(row)
    def levels(fixed):
        if fixed:
            # The first panel is the tail at |u|=1.
            prev = [0]+[(c2[j]-2*W*c1[j]+W*W*c0[j])//(W*W) for j in range(1,n+1)]
        else:
            prev = [0]+[costs[j-1][0] for j in range(1,n+1)]
        res = [prev[-1]]
        for count in range(1,nmax):
            dest = [0]*(count+1)
            for j in range(count+1,n+1):
                row = costs[j-1]
                dest.append(min(prev[i]+row[i] for i in range(count,j)))
            assert dest[-1]<=prev[-1]
            prev = dest
            res.append(prev[-1])
        return res
    loose = levels(False)
    # Reverse the panels, so the fixed level is the outermost plateau, 1.
    lengths,values = lengths[::-1],values[::-1]
    c0,c1,c2 = [0],[0],[0]
    for a,b in zip(lengths,values,strict=True):
        c0.append(c0[-1]+a)
        c1.append(c1[-1]+a*b)
        c2.append(c2[-1]+a*b*b)
    costs = [[costs[n-1-i][n-j] for i in range(j)] for j in range(1,n+1)]
    strict = levels(True)
    assert all(a<=b for a,b in zip(loose,strict,strict=True))
    return loose,strict


def tangent(x,n,atoms,B,err,D,u,sbar,slope):
    # D is a floor. Take the minimum including t beyond the last node.
    lam = F(slope)
    m = h(n,n,u)[1]
    vals = [F(t,S)+lam*(h(n,i,u)[0]-m) for i,t in enumerate(D)]
    raw = min(vals)
    high = lam*(h(n,len(D)-1,u)[0]-m)
    # In tanh(t) coordinates h''=4 cosh^4(t). The interpolation defect
    # is at most exp(4/n)/(2n^2).
    loss = lam*exp_range(F(4,n))[1]/(2*n*n*S)
    support = min(raw-loss,high)
    term = F(sum(w*D[i] for i,w in atoms),W*S)+F(err,S)
    lower = F(B,S)+x*(support-term)
    # A second tangent uses the local Euler condition at the endpoints
    # of every cell, with analytic control of the interpolation.
    anchored = F(2*10**20)
    for i in range(len(D)-1):
        a,b = vals[i],vals[i+1]
        # A lower parabola for D+lambda h, parametrized by relative
        # position in the tanh interval.
        if b-a>=4*loss:
            val = a
        elif a-b>=4*loss:
            val = b
        else:
            val = a-(4*loss+a-b)**2/(16*loss)
        anchored = min(anchored,val)
    tight = F(B,S)+x*(min(anchored,high)-term)
    assert tight>=lower
    return tight,dict(lambda_decimal=slope,base=shown(lower,lower,16),
                      refined=shown(tight,tight,16),tail_support_lower=shown(high,high)[0],
                      grid_penalty_bound=shown(loss,loss,18)[1],
                      max_c=shown(x*(1+sbar),x*(1+sbar),14)[1])


def make(x,slope,nmax,cut,n=1024,atoms=None):
    if atoms is None:
        atoms = upstream(x)
    B,err,D,u,sbar,record = overlap(x,n,atoms,cut,n*3)
    baseline,dual = tangent(x,n,atoms,B,err,D,u,sbar,slope)
    # Upper bound from the same grid after repairing its moment.
    residual = [h(n,n,u)[k]-sum(F(w,W)*h(n,i,u)[1-k] for i,w in atoms) for k in [0,1]]
    den = h(n,atoms[-1][0],u)[0]-h(n,atoms[0][0],u)[1]
    delta = max(map(abs,residual))/den
    assert den>0 and delta<F(min(atoms[-1][1],atoms[0][1]),W)
    upper = F(B+err,S)+2*x*delta
    assert baseline<upper
    print(x,"B*",shown(baseline,upper,15),flush=True)
    lengths,values = discretize(atoms,u)
    loose,dp = stair(lengths,values,nmax)
    cmax = x*(1+sbar)
    a,b = exp_range(-cmax)
    factor0 = F(a,S)/(2+2*x)
    r0 = cmax*cmax/(F(exp_range(cmax)[0],S)-1-cmax)
    factor = F(a,S)/(r0+2*x)
    assert 0<r0<2 and factor>factor0
    rows = []
    for N in range(3,nmax+1):
        # d_i<=N-1, permit a breakpoint at zero and separate the two halves.
        error,j = min((dp[i]+dp[N-1-i],i) for i in range(N))
        first = min(loose[i]+loose[N-1-i] for i in range(N))
        extra = factor*x*x*error/(2*S)
        excess = baseline+extra-upper
        rows.append(dict(N=N,positive_half_cuts=j,improvement=shown(extra,extra,17)[0],
                         first_floor=shown((baseline+factor0*x*x*first/(2*S))/2,
                                           (baseline+factor0*x*x*first/(2*S))/2,16)[0],
                         gap_vs_upper=shown(excess/2,excess/2,17)[0],
                         error_floor=shown((baseline+extra)/2,(baseline+extra)/2,16)[0]))
    return dict(x=x,n=n,cut=cut,nmax=nmax,input_points=len(atoms),grid=record,tangent=dual,
                moment_repair_abs=shown(F(0),delta,20)[1],interval_B=shown(baseline,upper,16),
                interval_probability=shown(baseline/2,upper/2,16),half_costs=dp,free_half_costs=loose,
                resolvent_shift=shown(r0,r0,16),rows=rows)


if __name__=="__main__":
    rows = [make(F(4),"0.02439090239819885",65,34),make(F(1,2),"0.13723271554282332",65,21)]
    emit("lower.json",rows)
