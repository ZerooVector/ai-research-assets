"""Optional floating interpolation diagnostics. Not a certificate."""
import json
from growth import seed, obj, read, ROOT
from preserve import generate


def data():
    rec=read(ROOT/"seeds.json")[1]["proposal"]
    rows=[]
    for n in (848,960):
        for k,v in enumerate([seed(n,rec),generate(n,rec,0,2)]):
            d=obj(*v,True,True)
            low={u:float(min(d[u])) for u in ("U","V","b","c")}
            assert min(low.values())<0 if k==0 else min(low.values())>0
            rows.append(dict(n=n,quadratic=bool(k),minima=low,feasible_search_start=bool(k)))
    return rows


if __name__=="__main__":
    print(json.dumps(data(),indent=2))
