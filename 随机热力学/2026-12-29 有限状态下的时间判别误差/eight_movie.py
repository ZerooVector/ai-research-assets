"""Exact finite-length realizations of the eight-state optimum."""
from arith import ROOT,F,S,shown,emit
from six_movie import experiment
import json


def run():
    sol = json.loads((ROOT/"eight.json").read_bytes())["optimum"]
    net = sol["ordered_pairs"],list(map(F,sol["weights"])),list(map(F,sol["centered_quantiles"]))
    test = json.loads((ROOT/"short_check.json").read_bytes())
    cases = []
    for i,cut in [(3,12),(5,10),(7,8),(9,7),(12,6),(14,5)]:
        x = F(1,2**i)
        row = experiment(*net,x,cut,1024)
        if i in [3,5]:
            lower = next(r["lower"] for r in test if F(r["lower"]["x"])==x)
            L = F(next(t for t in lower["rows"] if t["N"]==7)["error_floor"])
            a,b = map(F,lower["interval_probability"])
            U = F(row["probability"][1])
            row["seven_floor"] = L
            row["comparison"] = [shown(U-a,U-a,16)[1],shown(L-b,L-b,16)[0]]
            if F(row["comparison"][0])<F(row["comparison"][1]):
                row["threshold"] = row["comparison"]
        print(i,row["probability"],row["scaled"],row.get("comparison"),max(row["bins"]),flush=True)
        cases.append(row)
    assert "threshold" in cases[1]
    return dict(units=S,rows=cases)


if __name__=="__main__":
    emit("eight_movie.json",run())
