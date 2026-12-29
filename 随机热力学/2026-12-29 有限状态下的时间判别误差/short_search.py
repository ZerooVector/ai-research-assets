"""Public grid search for small x. The saved results are only candidates."""
import json
import sys
from arith import F, W, UPSTREAM, ROOT
sys.path.insert(0,str(UPSTREAM))
import activity
import numpy as np


def make(x,n):
    G,w,record = activity.solve_grid(x,1.,n)
    nodes = np.flatnonzero(w)
    weights = [round(float(w[i])*W) for i in nodes]
    weights[-1] += W-sum(weights)
    assert min(weights)>0
    return dict(x=str(F(x)),n=n,atoms=list(zip(nodes.tolist(),weights)),
                slope=str(record["dual"]*record["B"]),diagnostic=record)


if __name__=="__main__":
    data = [make(1/8,4096),make(1/32,16384)]
    (ROOT/"short_search.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8",newline="\n")
    for r in data:
        print(r["x"],r["n"],len(r["atoms"]),r["slope"])
