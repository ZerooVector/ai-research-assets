"""Acyclic current bounds for every hidden-state budget. Exact arithmetic."""
from fractions import Fraction as Q
import json
from pathlib import Path
import sys
from dual_check import prove,read
from levels import save
from activity import h as h0
from check import check

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT.parent / '后续研究'
scale = Q(7,20)
a = Q(19,21)
steps = [2,3,4,5,6,7,8,9]
# Exact pivot on the boundary total variation, selected in a preliminary search.
choices = {2: ('analytic',a),
           3: ('split3.7_fine_quad_plain_640_5.json',Q("0.905006727603")),
           4: ('split3.0_fine_quad_plain_320_16.json',Q("0.905182552992")),
           5: ('activity320_2.json',Q("0.905335474721")),
           6: ('activity320_2.json',Q("0.905471575292")),
           7: ('activity320_1.json',Q("0.905564193411")),
           8: ('activity320_0.25.json',Q("0.905636449881")),
           9: ('test750.json',Q("0.905692663906"))}


def atanh_low(t):
    assert 0<t<1
    # Integer-grid lower bound. Each term is nonnegative.
    S = 10**22
    r = t.numerator
    s = t.denominator
    y = t*S//1
    tot = 0
    for j in range(285):
        tot += y//(2*j+1)
        y = y*r*r//(s*s)
    return Q(tot,S)


def fmt(t,n=12):
    u = t*10**n//1
    return f'{u//10**n}.{u%10**n:0{n}d}'


def floor(n,rate,beta,pivot):
    assert 2<=n<=9 and 0<=beta<=4
    j = (n-1)*pivot
    assert j>h0 and a<=pivot<1
    gain = j*atanh_low(h0/j)-h0
    small = rate+scale*beta*gain
    # For T >= pivot the exact cut term plus the reduced internal
    # term is increasing. Check a strict lower bound on its derivative.
    d = Q(19,21)
    z = Q(575,1000)/((n-1)*d)
    slope = d/(1-d*d) - (n-1)*z/(1-z*z)
    assert (1-Q(575,1000))**2<1-a*a and h0<Q(575,1000) and slope>0
    big = scale*4*(pivot*atanh_low(pivot)+j*atanh_low(h0/j))
    return dict(B=n,states=n+1,pivot=str(pivot),multiplier=str(beta),
                constant=str(rate),below=fmt(small,14),above=fmt(big,14),
                lower=fmt(min(small,big)),baseline=fmt(4*scale*(a*atanh_low(a)+(n-1)*a*
                    atanh_low(h0/((n-1)*a)))))


def run(base=ROOT):
    src = read(base/'dual_input.json')
    levels = read(base/'dual_levels.json')
    table = []
    for n in steps:
        source,pivot = choices[n]
        if source=='analytic':
            beta = Q(4)
            rate = 4*scale*(a*atanh_low(a)+h0)
        else:
            if source in levels:
                row = prove(src[source],Q(levels[source]['eps']))
                assert row==levels[source]
            else:
                row = check(PREVIOUS/source,Q(1,10**6))
            beta = Q(row['base'])
            rate = Q(row['rate'] if 'rate' in row else row['bound'])
        result = floor(n,rate,beta,pivot)
        result['source'] = source
        table.append(result)
        print(n,result['lower'],result['below'],result['above'],flush=True)
    assert Q(table[5]['lower'])>Q('2.7113352330')
    assert Q(table[1]['lower'])>Q('2.73194')
    assert all(Q(r['lower'])>=Q(r['baseline']) for r in table)
    return table


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError("Run with assertions.")
    save(ROOT/'state_cap.json',json.dumps(run(),indent=2)+'\n')
