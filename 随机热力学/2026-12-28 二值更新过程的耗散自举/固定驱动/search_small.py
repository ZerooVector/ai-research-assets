"""Reproduce the small floating candidates. Only validation.py supplies enclosures."""
from path_search import obj, bits, initial, test, minimize, L, gap
from pathlib import Path
import json
import numpy as np


def encode(z, mask):
    r = obj(z, mask, True)
    h = np.diff(r['x'])
    t = (r['lam']-L)/gap
    cuts = [(u+v)/2 for u,v in zip(t[1:],t[2:])]+[t[-1]*1.2]
    return dict(
        brackets=[format(y, '.12g') for y in cuts],
        mass=[format(x, '.15g') for x in r['p']],
        spacing=[format(y, '.15g') for y in h],
        tilt=format(np.exp(r['eta']),'.15g'),
        fast=[format(w,'.15g') for w in r['w']],
        to_U=mask.tolist())


def small(n, k):
    m = bits(n,k)
    r = minimize(obj,initial(n),args=(m,),method='BFGS',jac=True,
                 options=dict(maxiter=3000,gtol=2e-8))
    data = obj(r.x,m,True)
    print(n,k,r.nit,r.message,r.fun,min(min(data['U']),min(data['V'])),
          np.max(np.abs(r.jac)),flush=True)
    return encode(r.x,m)


if __name__ == '__main__':
    test()
    all_data = [small(n,k) for n,k in [(3,0),(4,1),(5,3),(6,5),(8,21)]]
    import sys
    if len(sys.argv)!=2:
        raise SystemExit("Give a new output JSON path.")
    with Path(sys.argv[1]).open("x",encoding="utf8",newline="\n") as f:
        f.write(json.dumps(all_data,indent=2)+'\n')
