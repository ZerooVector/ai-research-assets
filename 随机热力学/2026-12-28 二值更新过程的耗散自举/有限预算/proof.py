"""Rebuild the global bound and its local saddle from decimal seed data."""
import sys
from pathlib import Path
import json
from station import station,network
from cover import proof

ROOT=Path(__file__).resolve().parent

def run():
    X,test=station()
    rec=network(X)
    data=[proof(k,X,True) for k in range(3)]
    return dict(newton=test,network=rec,cover=data,total=sum(z['counts']['boxes'] for z in data))

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError("Use python -B proof.py [--write]. Do not use -O.")
    data=run()
    txt=json.dumps(data,indent=2,sort_keys=True)+'\n'
    out=ROOT/'four.json'
    print(data['total'],data['network']['clock'])
    if sys.argv[1:]:
        out.write_text(txt,encoding='utf8',newline='\n')
    else:
        assert out.read_text(encoding='utf8')==txt
