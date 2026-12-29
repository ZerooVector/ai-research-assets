"""Non-tilted full-path error via integer convolution of forward jump laws."""
from arith import F, W, S, ROOT, grid, h, exp_range, shown, emit
import json
from math import gcd
from functools import reduce


def exact_ring(x,n,atoms,cut):
    assert isinstance(x,F) and x>0 and n>=1
    g = reduce(gcd,[n]+[i for i,w in atoms])
    n = n//g
    atoms = [(i//g,w) for i,w in atoms]
    assert all(i>0 and w>0 for i,w in atoms)
    assert len(set(i for i,w in atoms))==len(atoms)
    assert sum(w for i,w in atoms)==W
    assert atoms[0][0]<=n<=atoms[-1][0]
    step,u,s = grid(n,atoms[-1][0])
    m0,m1 = h(n,n,u)
    if len(atoms)>1:
        l,r = atoms[0][0],atoms[-1][0]
        r0,r1 = [m-sum(F(w,W)*h(n,i,u)[1-k] for i,w in atoms)
                 for k,m in enumerate([m0,m1])]
        den0 = h(n,r,u)[0]-h(n,l,u)[1]
        den1 = h(n,r,u)[1]-h(n,l,u)[0]
        assert den1>=den0>0
        lo = min(r0/den0,r0/den1)
        hi = max(r1/den0,r1/den1)
    else:
        assert atoms[0][0]==n
        lo = hi = F(0)
    kernel = {}
    low = []
    for j,(i,w) in enumerate(atoms):
        v = F(w,W)
        if j==0:
            v -= hi
        if j==len(atoms)-1:
            v += lo
        assert v>0
        one = (v*(S+u[i][0])//2)
        neg = (v*(S-u[i][1])//2)
        assert min(one,neg)>0
        kernel[i],kernel[-i] = one,neg
        low.append([i,one,neg])
    assert sum(kernel.values())<=S
    # One-sided propagated probabilities, including Poisson coefficients.
    mass = {0:exp_range(-x)[0]}
    total=tie=negative=0
    for j in range(cut+1):
        total += sum(mass.values())
        tie += mass.get(0,0)
        negative += sum(v for i,v in mass.items() if i<0)
        if j==cut:
            break
        dest = {}
        for i,w in kernel.items():
            for k,v in mass.items():
                dest[k+i] = dest.get(k+i,0)+w*v
        den = S*x.denominator*(j+1)
        mass = {i:v*x.numerator//den for i,v in dest.items() if v*x.numerator>=den}
    slack = S-total
    assert 0<=slack<10**11,slack
    a = F(negative*2+tie,2*S)
    b = a+F(slack,S)
    return dict(x=x,N=2*len(atoms)+1,n=n,cut=cut,atoms=atoms,transfer=shown(lo,hi,22),
                kernel_floor=low,missing_units=slack,negative_floor=negative,tie_floor=tie,
                probability=shown(a,b,15))


def run():
    trials = json.loads((ROOT/"ring.json").read_bytes())
    data = []
    for x,cut in [(F(4),35),(F(1,2),21)]:
        base = exact_ring(x,1,[(1,W)],cut)
        # Paper's two-strength example: use a placeholder weight and solve the exact budget.
        paper = exact_ring(x,5,[(4,W//2),(6,W//2)],cut)
        results = [base]
        for row in trials:
            if F(row["x"])!=x:
                continue
            case = exact_ring(x,row["n"],row["atoms"],cut)
            assert F(case["probability"][1])<F(results[-1]["probability"][0])
            assert abs(F(case["probability"][0])*2-F(str(min(
                q["B"] for q in row["history"]))))<F(1,10**9)
            print(x,case["N"],case["probability"],flush=True)
            results.append(case)
        assert len(results)==14
        if x==4:
            assert F(results[1]["probability"][1])<F(paper["probability"][0])
        data.append(dict(x=x,paper=paper,rings=results))
    emit("ring_check.json",data)


if __name__=="__main__":
    run()
