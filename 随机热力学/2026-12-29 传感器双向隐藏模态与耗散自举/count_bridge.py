"""Alternative proof on [g_s, 2.86]. Same arithmetic, no .NET dependency."""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys
import count_tilt as t
from count_audit import polynomial,edges
from rapid_threshold import score


def run():
    # All constants and the tilt retain the original normalization.
    old=t.END
    t.END=Q("2.86")
    try:
        failed=[]
        for g in t.ranges(t.GLO,t.END,72):
            c=t.Data(g)
            for x in (-1,1):
                for y in t.ranges(Q(-1),Q(1),64):
                    result=t.near(c,t.I(0,Q(1,40)),(x,y))
                    if result is None or result[0].lo<=0:
                        failed.append(dict(g=t.view(g,9),x=x,y=t.view(y,5),
                                           bracket=t.view(result[0],12) if result else None))
        assert failed
        saved=t.run(96,1)
        (lo,hi),_=score(Q(3,5),t.END)
        assert lo>0
        return dict(critical=t.thresholds(),unresolved_72=failed,coverage=saved,
                    rapid_at_286=t.pretty(lo,hi,20),
                    polynomial=polynomial(),edge=edges(t.I(t.END)))
    finally:
        t.END=old


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("Use without -O. Optional --write.")
    data=run()
    print(len(data["unresolved_72"]),"unresolved on 72 strips, 96 strips passed.")
    print(data["coverage"]["totals"],data["rapid_at_286"])
    dest=Path(__file__).with_suffix(".json")
    if sys.argv[1:]:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    assert data==json.loads(dest.read_bytes())
