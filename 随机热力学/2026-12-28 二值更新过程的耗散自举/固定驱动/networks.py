"""Additional networks. Produces a table for every tested size."""
from validation import ROOT, run
from fractions import Fraction as Q
import json
import sys


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise SystemExit("python -B networks.py [--write]")
    write = bool(sys.argv[1:])
    run("families.json","large.json",write)
    data = sum([json.loads((ROOT/name).read_bytes()) for name in ["small.json","large.json"]],[])
    rows = ["states,B,dim_forward,dim_backward,lower,upper,jumps_low,jumps_high"]
    last = 3
    for r in data:
        assert Q(r['value'][1])<last
        last = Q(r['value'][0])
        rows.append(",".join(map(str,[r['states'], r['B'], r['forward_dimension'],
                       r['reverse_dimension'],*r['value'],*r['activity']])))
    txt = "\n".join(rows)+"\n"
    if write:
        (ROOT/"costs.csv").write_text(txt,encoding='utf8',newline='\n')
    else:
        assert (ROOT/"costs.csv").read_text(encoding='utf8')==txt
