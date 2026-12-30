"""Rational constants, shortest intervals and audit of all numerical gates."""
from fractions import Fraction as Q
from pathlib import Path
import csv
import json
import io
import sys

ROOT = Path(__file__).resolve().parent


def decimal(x,n):
    p = abs(x)
    return ("-" if x<0 else "")+str(p//10**n)+"."+str(p%10**n).zfill(n)


def interval(x,y,n):
    assert x<=y
    return [decimal(int(x*10**n//1),n),decimal(int(-((-y*10**n)//1)),n)]


def poly(z):
    return 20*z**5+40*z**4+46*z**3+17*z*z-12*z-6


def energy(l,r):
    return (1024*(1-r)**3*(8*l**4+24*l**3+48*l*l+45*l+15)
            /(229635*(1-2*l*l)))


def B(n):
    return (1-Q(1,(2*n+1)**2))/486


def limit(n):
    return B(n//2)+B((n+1)//2)


def side(n):
    A = Q(8,27)
    w = Q(3,16)
    dx = 2*w/(2*n+1)
    grid = [i*dx for i in range(n+1)]
    heights = [A*x*(1-x/(2*w)) for x in grid]
    discrete = Q(3,8)*sum((r-l)**2/dx for l,r in zip(heights,heights[1:]))
    assert discrete==B(n)
    atoms = [(i*dx,Q(1,3*i)) for i in range(1,n+1)]
    lin = Q(2048,729)*sum(u*x*x*(Q(3,8)-x) for x,u in atoms)
    quad = Q(2048,243)*sum(u*v*x*y*min(x,y) for x,u in atoms for y,v in atoms)
    assert lin==2*quad and quad==discrete
    return discrete


def arithmetic():
    lo,hi = 0,10**36
    while hi>lo+1:
        m = (lo+hi)//2
        if poly(Q(m,10**36))<0:
            lo = m
        else:
            hi = m
    z,u = Q(lo,10**36),Q(hi,10**36)
    assert poly(z)<0<poly(u) and 2*u*u<1
    l,r = energy(z,u),energy(u,z)
    assert l<r<Q("0.058999531471964")
    assert energy(Q(0),Q(0))==Q(1024,15309)
    data = {"positive_root":interval(z,u,36),"limsup_upper":interval(l,r,32),
            "k1":str(energy(Q(0),Q(0))),"budgets":[]}
    values = [side(i) for i in range(33)]
    for n in range(33):
        v = [values[i]+values[n-i] for i in range(n+1)]
        opt = [i for i,x in enumerate(v) if x==max(v)]
        assert max(v)==limit(n)
        assert opt==sorted(set([n//2,(n+1)//2]))
        if n:
            assert limit(n)>limit(n-1)
        data["budgets"].append(dict(added=n,optimal_left=opt,cost_saving=str(max(v)),
            scaled_interval=interval(max(v),max(v),18),one_side=str(B(n)),
            tangent_ninth=str(max(v)*Q(7,45)**3)))
    assert limit(1)==Q(4,2187) and limit(2)==Q(8,2187)
    assert Q(1,243)*Q(7,45)**3==Q(343,22143375)
    return data


def physical():
    data = json.loads((ROOT/"machines.json").read_bytes())
    rows,flag = [],{}
    for o in data["models"]+data["controls"]:
        def bounds(k):
            a,b = map(Q,o[k])
            assert a<b
            return a,b

        c,d = bounds("cost")
        e,f = bounds("external")
        g,h = bounds("internal")
        i,j = bounds("baseline")
        u,v = bounds("saving")
        assert max(c,e+g,i-v)<=min(d,f+h,j-u)
        a = Q(o["a"])
        l,r = bounds("chi_enclosure")
        assert l>0
        L,R = bounds("by_true_chi")
        possible = [p/a**6/x**3 for p in (u,v) for x in (l,r)]
        assert max(L,min(possible))<=min(R,max(possible))
        assert o["derivative_orders"]==[0,2*o["B_states"]]
        if o["mode"]=="matched":
            assert u>0
            n = o["B_states"]-2
            theta = Q(o["theta"])
            theory = B(o["left"])+(1-(theta-1)**2)*B(o["right"])
            assert theory==Q(o["predicted_limit"])<=limit(n)
            error = max(abs(L-theory),abs(R-theory))
            acceptance = error<Q(1,500000) and o["grouping"].count("b")==n//2
            assert o["within_2e_6"]==acceptance
            key = o["case"]+" "+o["a"]
            flag[key]=flag.get(key,0)+int(acceptance)
            rows.append((o["case"],o["a"],n,o["grouping"],o["predicted_limit"],
                         o["by_true_chi"][0],o["by_true_chi"][1],acceptance))
        else:
            assert v<0
    assert len(rows)==56 and len(data["controls"])==3
    assert sum(flag.values())==30
    for name in ["tangent 1/10000000","tangent 1/1000000000",
                 "deep 1/10000","deep 1/100000"]:
        assert flag[name]==7
    out = io.StringIO()
    wr = csv.writer(out,lineterminator="\n")
    wr.writerow(["case","a","extra_phases","modes","limit","ratio_low","ratio_high",
                 "within_2e_6_and_correct_counts"])
    wr.writerows(rows)
    return flag,out.getvalue()


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("No options or --write required.")
    result = arithmetic()
    result["counts"],table = physical()
    for name,body in [("checks.json",json.dumps(result,indent=2)+"\n"),("finite.csv",table)]:
        if sys.argv[1:]:
            (ROOT/name).write_text(body,encoding="utf8",newline="\n")
        assert (ROOT/name).read_text(encoding="utf8")==body
    print(result["limsup_upper"],result["counts"])
