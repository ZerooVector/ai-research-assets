"""Verify rejected floating proposals, not used in the upper bound."""
from validation import ROOT, check, Q
import sys
import json

if __name__=='__main__':
    if sys.argv[1:] not in ([],['--write']):
        raise SystemExit('python -B rejected.py [--write]')
    records = json.loads((ROOT/'rejected_input.json').read_bytes())
    out = []
    for rec in records:
        r = check(rec,negative=True)
        if 'value' in r:
            assert Q(r['value'][0])>Q(273,100)
            out.append(dict(B=r['B'],value=r['value']))
        else:
            assert r['negative']
            out.append(r)
        print(out[-1],flush=True)
    txt = json.dumps(out,indent=2)+'\n'
    if len(sys.argv)>1:
        (ROOT/'rejected.json').write_text(txt,encoding='utf8',newline='\n')
    else:
        assert (ROOT/'rejected.json').read_text(encoding='utf8')==txt
