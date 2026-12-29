"""Refine a fixed-drive positive mesh on each side. Cross-check by running closed_check.py."""
import json
import sys
from pathlib import Path
import numpy as np
from refine import parameters, vector, fit, gradient

ROOT = Path(__file__).resolve().parent


def interpolate(z, count):
    x,w,t = parameters(z)
    n = len(x)
    old = (np.arange(n)+.5)/n
    new = (np.arange(count)+.5)/count
    def interp(y):
        return np.interp(new,np.r_[0.,old,1.],np.r_[(3*y[0]-y[1])/2,y,(3*y[-1]-y[-2])/2])
    return vector(interp(x),interp(t),np.exp(interp(np.log(w))))


def run(stop, label):
    raw = json.loads((ROOT/"refine.json").read_bytes())["cases"]
    cases = []
    for rec in raw:
        if rec["n"] != 12:
            continue
        g = rec["g"]
        z = np.asarray(rec["candidate"])
        for n in [16,24,32,48,64,96,128,192,256,384,512]:
            if n > stop:
                break
            seed = interpolate(z,n)
            if not np.isfinite(gradient(seed,g)[0]):
                print("infeasible",g,n,flush=True)
                cases.append(dict(g=g,n=n,stop="infeasible start",initial=seed.tolist()))
                break
            z, r = fit(seed,g,40)
            r.update(g=g,n=n)
            cases.append(r)
            print(g,n,r["nit"],r["claim"],r["stop"],r["max_gradient"],flush=True)
            (ROOT/(label+".json")).write_text(json.dumps(dict(cases=cases),indent=2)+"\n",encoding='utf8',newline='\n')


if __name__ == '__main__':
    run(int(sys.argv[1]),sys.argv[2])
