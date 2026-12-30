"""Rebuild all unrestricted dual levels, then invert the activity bounds."""
from pathlib import Path
import json
import sys
import csv
from io import StringIO
from fractions import Fraction as Q
from dual_check import prove,read,phi,hlow,HIGH

ROOT = Path(__file__).resolve().parent


def levels():
    sols = {}
    for name,data in read(ROOT/'dual_input.json').items():
        for e in (5,10,20,30,50,80,100,200,500,1000,2000,5000):
            try:
                sols[name] = prove(data,Q(e,10**8))
                break
            except ValueError as exc:
                reason = exc
        else:
            raise ArithmeticError((name,reason))
    assert len(sols)==21
    return sols


def invert(sols,targets):
    hist = []
    for name,r in sols.items():
        rate = Q(r['rate'])
        beta = Q(r['base'])
        if beta:
            hist.append((beta,rate,name))

    def best(M):
        gain = Q(7,20)*(M*phi(hlow/M)/4-hlow)
        return max((rate+beta*gain,name) for beta,rate,name in hist)

    out = StringIO()
    writer = csv.writer(out,lineterminator='\n')
    writer.writerow(['target','jump_floor','exit_rate_floor','verified_rate_floor','certificate'])
    def display(x,n):
        t = x*10**n//1
        return f'{t//10**n}.{t%10**n:0{n}d}'
    for price in targets:
        l,r = 10000,1000000
        while r-l>1:
            m = (l+r)//2
            if best(Q(m,10000))[0]>Q(price):
                l = m
            else:
                r = m
        M = Q(l,10000)
        bound,src = best(M)
        assert Q(display(bound,15))>Q(price)
        writer.writerow([price,display(M,4),display((1+M)*21/40,8),display(bound,15),src])
    return out.getvalue()


def save(path,content):
    if sys.argv[1:]:
        path.write_text(content,encoding='utf8',newline='\n')
    else:
        assert path.read_text(encoding='utf8')==content


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('python -B levels.py [--write]')
    sol = levels()
    best = max((Q(v['rate']),k) for k,v in sol.items())
    print('unconditional',best,sol[best[1]],flush=True)
    assert best[0]>Q('2.711188451701')
    save(ROOT/'dual_levels.json',json.dumps(sol,indent=2)+'\n')
    targets = ['2.712077829620','2.711453411502','2.711282173885','2.711264979295',
               '2.711252814916','2.711244310706','2.711238384620','2.711230','2.711225','2.711220','2.711210']
    text = invert(sol,targets)
    print(text)
    save(ROOT/'speed.csv',text)
