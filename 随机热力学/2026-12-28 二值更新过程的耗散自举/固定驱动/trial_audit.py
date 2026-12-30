"""A rejected sign convention, and a log of exploratory searches."""
import sys
from pathlib import Path
import json
from pivot_check import check
from levels import save
from fractions import Fraction as Q

ROOT=Path(__file__).resolve().parent


def audit():
    rec = json.loads((ROOT/'orientation36.json').read_bytes())
    prev = next(q for q in json.loads((ROOT/'families.json').read_bytes()) if len(q['mass'])==36)
    assert all(prev[k]==rec[k] for k in prev if k!='fast')
    assert len(prev['fast'])==len(rec['fast'])
    assert [i for i,(u,v) in enumerate(zip(prev['fast'],rec['fast'])) if u!=v]==[32]
    assert Q(prev['fast'][32])==-Q(rec['fast'][32])
    # Independently check the signs via the left-to-right construction
    # used in the first release, whose convention fixes the first component.
    from validation import check as left_check
    other = left_check(rec)
    data = check(rec)
    assert max(Q(other['value'][0]),Q(data['rate'][0]))<=min(Q(other['value'][1]),Q(data['rate'][1]))
    import pivot_check as pc
    from decimal import localcontext
    p,x,C,lo,hi = pc.rational(rec)
    with localcontext() as ctx:
        ctx.prec = pc.digits+4
        piv = pc.Pivot(lo,hi)
        for i in range(len(p)-2):
            _,vec = piv.check(rec,p,i)
            assert vec[0].lo>0
    assert Q(data['rate'][0])>Q('2.74550')
    trials = json.loads((ROOT/'mixed_trials.json').read_bytes())
    assert len(trials)==13
    table = {}
    for name,run in sorted(trials.items()):
        stat = run['history'][-1]
        table[name] = {key:stat[key] for key in ['step','status','estimate','cuts']}
    assert max(a["estimate"] for a in table.values())<2.711188451701
    return dict(orientation36=data['rate'],unverified_searches=table)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('python -B trial_audit.py [--write]')
    save(ROOT/'trial_audit.json',json.dumps(audit(),indent=2)+'\n')
