"""Form rational suggestions for the paired-class lower bound, using the active mesh."""
import json
from closed_probe import ROOT, get, residual

if __name__ == '__main__':
    results = []
    for r in json.loads((ROOT/"deep.json").read_bytes())["cases"]:
        if not ((r["g"]==2.2 and r['n']==64) or (r['g'] in (1.5,1.,.8,.65) and r['n']==128)):
            continue
        u,k,x,w,t = get(r)
        mu,nu = residual(r)
        results.append(dict(g=r["g"],n=r["n"],K=k.tolist(),x=x.tolist(),nu=float(nu)))
    (ROOT/"closed_inputs.json").write_text(json.dumps(results,indent=2)+"\n",encoding="utf8",newline="\n")
