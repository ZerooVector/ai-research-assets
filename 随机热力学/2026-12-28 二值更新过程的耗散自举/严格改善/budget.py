"""Rational interval tests of budget conversion, floors, repeated strict steps."""
import sys
import json
from pathlib import Path
from fractions import Fraction as Q

if not __debug__:
    raise RuntimeError("Run without -O.")
ROOT=Path(__file__).resolve().parent


def log_unit(x):
    assert 1<=x<=2
    r=(x-1)/(x+1)
    p=r
    s=Q(0)
    for k in range(55):
        s+=p*2/(2*k+1)
        p*=r*r
    return s,s+2*p/111/(1-r*r)


LOG_TWO=log_unit(Q(2))


def floors(m):
    n=m-1
    assert type(n) is int and n>=1
    b=n.bit_length()-1
    z=log_unit(Q(n,1<<b))
    lo,hi=[n*(z[i]+b*LOG_TWO[i]) for i in range(2)]
    assert lo//1==hi//1
    return lo//1


def bound(m):
    return 8*m+floors(m)


def table():
    out=["B_input,total_input,B_improved,total_improved,total_if_all_real,integer_part"]
    for m in (2,3,4,5,9,10,16,30,48,49,99,100,456,960,1360,10**6):
        v=bound(m)
        assert m<6*m+2<=v<bound(m+1)
        out.append(",".join(map(str,[m,m+1,v,v+1,6*m+3,floors(m)])))
    return "\n".join(out)+"\n"


def build():
    assert bound(48)==564 and bound(1360)==20684
    targets=[49,100,1361]
    stairs=[]
    for n in targets:
        chain=[n]
        for _ in range(5):
            m=chain[-1]-1
            chain.append(bound(m)+1)
        stairs.append(chain)
    for q in range(2,10001):
        assert (q-2)*8<=q*q
        # pi^2 < 10 and 10/16 < 1 suffice for the polygon slack.
        assert 10*(q-2)<2*q*q
    # Count all sizes b of the pinned Perron set, free dimensions and contrasts.
    counts=0
    for m in range(2,200):
        u=bound(m)
        extra=u-8*m
        for b in range(1,m+1):
            q=m-b+2
            regular=q-2
            active=q+1-2
            r=2*active
            assert q>=2 and regular>=0
            assert m+r+q+1+r<=6*m+2
            assert m+r+q+1+r+2*(m-1)+extra<=u
            counts+=1
    return dict(chains_total_states=stairs,pinned_counts=counts,polygon_tests=9999)


def retain(name,txt,write=False):
    p=ROOT/name
    if write:
        p.write_text(txt,encoding="utf8",newline="\n")
    elif p.read_text(encoding="utf8")!=txt:
        raise AssertionError(name)


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise SystemExit("python -B budget.py [--write]")
    write=bool(sys.argv[1:])
    retain("budget.csv",table(),write)
    r=build()
    retain("budget.json",json.dumps(r,indent=2)+"\n",write)
    print(r)
