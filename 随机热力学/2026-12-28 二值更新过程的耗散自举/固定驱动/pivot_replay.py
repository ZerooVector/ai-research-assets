"""Reconstruct four independently certified witnesses and compare both methods."""
import json
from pathlib import Path
import sys
from fractions import Fraction as Q
from pivot_check import I,D,iv,check,log
from itertools import product
from levels import save

ROOT = Path(__file__).resolve().parent


def test():
    # Endpoint tests cover all sign patterns in interval multiplication.
    cases = [I(l,h) for l in range(-3,4) for h in range(l,4)]
    for a,b in product(cases,repeat=2):
        c = a*b
        for x,y in product([a.lo,a.hi],[b.lo,b.hi]):
            assert c.lo*D<=x*y<=c.hi*D
    for p in range(1,40):
        x = iv(Q(p,7))
        y = log(x)+log(iv(1)/x)
        assert y.lo<=0<=y.hi
    # Compare a previous witness in the two parameterizations. Choose
    # the same left endpoint signs for an exact overlap check.
    old = json.loads((ROOT/'proposal.json').read_bytes())[-1]
    row = json.loads((ROOT/'small.json').read_bytes())[-1]
    n = row['B']
    old.update(pivot=[0]*(n-2),sign=[1]*(n-2),
               centres=['1.79556','3.62536','6.67087','11.43305','18.92012','35.36022'])
    result = check(old)
    def overlap(pair1,pair2):
        assert max(Q(pair1[0]),Q(pair2[0]))<=min(Q(pair1[1]),Q(pair2[1]))
    overlap(result['rate'],row['value'])
    overlap(result['jumps'],row['activity'])
    for key in ('mu','alpha','delta','P','N','spectrum'):
        assert len(result[key])==len(row[key])
        for x,y in zip(result[key],row[key]):
            overlap(x,y)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('python -B pivot_replay.py [--write]')
    test()
    records = json.loads((ROOT/'pivot_seeds.json').read_bytes())
    previous = Q('2.711282173885')
    output = []
    for rec in records:
        data = check(rec['proposal'])
        print(data['B'],data['rate'],data['jumps'],flush=True)
        assert Q(data['rate'][1])<previous
        output.append(data)
        previous = Q(data['rate'][0])
    assert [d['B'] for d in output]==[152,180,212,248]
    upper = Q(output[-1]['rate'][1])
    low = max(Q(d['rate']) for d in json.loads((ROOT/'dual_levels.json').read_bytes()).values())
    assert low<upper<Q('2.711238384620') and upper-low<Q('0.00005')
    save(ROOT/'pivot.json',json.dumps(output,indent=1)+'\n')
