"""Worst-case observation errors with the mean B visit fixed as unit of time."""
from verify import ROOT, F, json, verify, rounded

def report():
    raw=json.loads((ROOT/"corrected_1280_17.0.json").read_text(),parse_float=F)
    result=verify("corrected_1280_17.0.json",F(1,10**6))
    v=F(result["lower_num"], result["lower_den"])
    a=F(19,21)
    u,w,c,m,k,D=[rounded(raw["values"][i]) for i in "uwcmkD"]
    C=18*20/a+a
    values=[C*abs(m-17*w),D,F(4)]
    error=[F("0.000001"),F("0.0005"),F("0.001")]
    visit=v*20/7
    tolerated=visit-sum(x*y for x,y in zip(values,error))
    assert tolerated*F(7,20)>F("2.7057")
    out=dict(order=["Hhat(17)","Hsecond(0)","tail_exponent_shortfall"],
             sensitivities_per_visit=list(map(str,values)),assumed_errors=list(map(str,error)),
             fixed_clock_floor_12=int(tolerated*F(7,20)*10**12),
             per_visit_floor_12=int(tolerated*10**12),laplace_target=str((20/a)/C))
    print(out)
    (ROOT/"sensitivity.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf8",newline="\n")

if __name__=="__main__":
    report()
