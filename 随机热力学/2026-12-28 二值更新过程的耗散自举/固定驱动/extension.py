"""Validate the next four large chains, and state and jump exclusions."""
from pathlib import Path
from fractions import Fraction as Q
import json
import sys
import csv
from pivot_check import check
from levels import invert,save

ROOT = Path(__file__).resolve().parent


def load(file):
    return json.loads((ROOT/file).read_bytes())


def main():
    levels = load('dual_levels.json')
    low = max(Q(v['rate']) for v in levels.values())
    cap = {w['states']:Q(w['lower']) for w in load("state_cap.json")}
    with (ROOT/'costs.csv').open(encoding='utf8') as f:
        path = {int(w['states']):Q(w['upper']) for w in csv.DictReader(f)}
    for m,n in [(13,5),(41,7),(97,8)]:
        assert path[m]<cap[n]
    extra = []
    prices = []
    last = Q(load('pivot.json')[-1]['rate'][0])
    for record in load('extension_seeds.json'):
        result = check(record['proposal'])
        print(result['B'],result['rate'],result['jumps'],flush=True)
        assert low<Q(result['rate'][0])<Q(result['rate'][1])<last
        scaled = -(-Q(result['rate'][1])*10**12//1)
        prices.append(f"{scaled//10**12}.{scaled%10**12:012d}")
        last = Q(result['rate'][0])
        extra.append(result)
    assert [v['B'] for v in extra]==[288,336,392,456]
    assert Q(prices[-1])<Q('2.711227') and Q(prices[-1])-low<Q('0.000039')
    data = invert(levels,prices)
    save(ROOT/'extension.json',json.dumps(extra,indent=1)+'\n')
    save(ROOT/'extension_speed.csv',data)
    print(data)


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit("python -B extension.py [--write]")
    main()
