"""Recheck continuation meshes independently of optimization and gradient code."""
import json
from verify import F, emit, ROOT
from mesh_check import convert, evaluate


def run(stem):
    raw = json.loads((ROOT/(stem+".json")).read_bytes(), parse_float=F)
    rows, last = [], {}
    for rec in raw["cases"]:
        if "candidate" not in rec:
            rows.append({k: rec[k] for k in ("g","n","stop")})
            continue
        g = rec["g"]
        data = convert(rec)
        c = evaluate(data, g)
        lo, hi = map(F,c["sigma"])
        assert lo-F(1,10**10)<rec["claim"]<hi+F(1,10**10)
        assert hi<last.get(g, 10000)
        last[g] = lo
        rows.append(c)
        print(g, sum(c["n"]), c["sigma"][1], flush=True)
    emit(stem+"_bounds.json", rows)


if __name__ == "__main__":
    run("refine")
