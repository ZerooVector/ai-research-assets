"""Recheck the old unrestricted certificate and all cross-file comparisons."""
from fractions import Fraction as Q
import json
import sys
from pathlib import Path
from csv import DictReader

ROOT = Path(__file__).resolve().parent
LOW = ROOT.parent / "后续研究"
sys.path.insert(0,str(LOW))
import check as previous


def read(name):
    return json.loads((ROOT/name).read_bytes())


def go():
    cert = previous.check(LOW/"fine_quad_plain_960_16.json",Q(1,10**6))
    low = Q(cert['bound'])
    assert low>Q('2.711185196073')
    tab = read("small.json")+read("large.json")
    assert len(tab)==len({q['B'] for q in tab})==24
    assert all(Q(x['value'][0])>low for x in tab)
    chosen = tab[-1]
    high = Q(chosen['value'][1])
    assert chosen['B']==128 and high<Q('2.711282173885')
    assert high-low<Q('0.000097')
    closed = max(Q(r['original_clock']) for r in read("closed.json"))
    assert closed>Q('2.7256012023798')
    small = next(v for v in tab if v['B']==8)
    assert Q(small['value'][1])<Q('2.721185027363')<closed
    assert closed-high>Q('0.014319')
    assert chosen['forward_dimension']==chosen['reverse_dimension']==65
    assert small['forward_dimension']==small['reverse_dimension']==5
    with (LOW/"上界"/"bounds.csv").open(encoding="utf8") as f:
        old = list(DictReader(f))[-1]
    assert Q(old['lower'])>high and Q(old['upper'])<=Q('2.727406712316')
    assert 1000*(high-low)<6*(Q(old['lower'])-low)
    print("previous",low,"closed",closed,"new",high,"gap < 0.000097")


if __name__=="__main__":
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError("Run with no arguments and no -O")
    go()
