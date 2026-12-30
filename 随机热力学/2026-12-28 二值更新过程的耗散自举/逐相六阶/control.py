"""Reproduce the failed physical signs and remove the fast-coordinate repair."""
from real import *

FAIL=[("series",(0,2,-1),"1e-8","1e12","1e-20"),
      ("equal",(2,4,-1),"1e-7","1e16","1e-26"),
      ("cycle",(2,4,-1),"1e-7","1e16","1e-26"),
      ("sparse",(1,4,-1),"1e-7","1e16","1e-26")]


def signs():
    rows=[]
    for name,label,eta,lam,s in FAIL:
        data,A,h,J=graph(name)
        q,r,tests=coef(data,A,h,J)
        t=next(z for z in tests if z[0]==label)
        info=extension(A,h,J,t,r,it(eta),it(lam),it(s),diagnose=True)
        assert Q(info["minimum_Ah"][1])<0 or Q(info["maximum_Aij"][0])>0
        assert extension(A,h,J,t,r,it(eta),it(lam),it(s)) is None
        rows.append(dict(case=name,trial=label,eta=eta,Lambda=lam,s=s,**info))
    return rows


def physical_fail():
    d,A,h,J=graph("series")
    rows=[]
    for delta,a in [("1e-7","1e-7"),("1e-3","1e-3"),("1e-3","1e-5"),(".05","1e-3"),(".005","1e-5")]:
        info=realize(A,h,J,a,delta,diagnose=True)
        assert Q(info["off_diagonal"][0])>0
        rows.append(dict(case="series",delta=delta,a=a,**info))
    return rows


def ablate():
    repaired=json.loads((ROOT/"rotation.json").read_bytes())
    out=[]
    for name,ref in zip(CASES,repaired,strict=True):
        raw=batch(name,repair=False)
        assert ref["source"]["case"]==name and Q(ref["tested_sum"][0])>0
        if name=="series":assert raw["tested_sum"]==ref["tested_sum"]
        else:assert Q(raw["tested_sum"][1])<0
        out.append({"case":name,"normal":ref["tested_sum"],"ablation":raw["tested_sum"],
                    "positive":raw["positive"],"negative":raw["negative"],"rows":raw["trials"]})
    return out


if __name__=="__main__":
    emit("control.json",{"sign_rejections":signs(),"rate_rejections":physical_fail(),"ablation":ablate()})
