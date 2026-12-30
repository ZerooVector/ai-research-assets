"""Optional regeneration of floating proposals with specified package versions."""
import sys
from fractions import Fraction as Q
from bounds import ROOT
from gap import problem
import json

rows = [[],[(-.01,.0269)],[(.028,.081)],[(.082,.159)],[(.161,.50)]]
fixed = [
    (512,[26],["38.93401384"]),
    (4096,[21,642],["233.53183293","4.23754768"]),
    (8192,[9,1344,480],["767.38971295","3.7202225","2.84325379"]),
    (8192,[7,1388,574,216,972],
        ["260.53380785","3.05826607","1.44544616","2.49061561","1.0008041"])
]


def propose():
    solver=problem(1024,1.,256)
    n=10**23
    weights=[]
    proposals=list(fixed)
    for h,row in enumerate(rows):
        _,_,a,_,u,b=solver(row,True)
        weights.append([Q(float(v))*n//1 for v in a[1:]])
        if h==0:
            proposals.append((1024,[round(float(i)*1024) for i in u],
                              [format(i,".12f") for i in b]))
    return {"scale":n,"weights":weights,"trials":proposals}


if __name__=="__main__":
    obj=propose()
    buf=json.dumps(obj,indent=2,ensure_ascii=False)+"\n"
    p=ROOT/"witness.json"
    if sys.argv[1:]==["--write"] and not p.exists():
        p.write_text(buf,encoding="utf8",newline="\n")
    else:
        print("Bitwise match with frozen proposals:",p.read_text(encoding="utf8")==buf)
