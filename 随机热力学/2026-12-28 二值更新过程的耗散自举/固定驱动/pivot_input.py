"""Encode a floating proposal with a non-tiny pivot for each eigenvector."""
from pathlib import Path
import json
from enlarge import inverse
from path_search import jacobi, gap,L
import numpy as np
import sys


def encode(rec):
    p,x,y = inverse(rec)
    c,d,e,lam,f = jacobi(p,x)
    idx = np.argmax(abs(f[:,2:]),axis=0)
    sign = np.sign(f[idx,np.arange(2,len(x))]).astype(int)
    rec['pivot'] = idx.tolist()
    rec['sign'] = sign.tolist()
    rec['centres'] = [format((t-L)/gap,'.16g') for t in lam[2:]]
    return rec


if __name__=='__main__':
    for src in sys.argv[1:]:
        path = Path(src)
        data=encode(json.loads(path.read_bytes()))
        (path.parent/(path.stem+'_input.json')).write_text(
            json.dumps(data,indent=2)+'\n',encoding='utf8',newline='\n')
