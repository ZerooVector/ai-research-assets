"""Independent sanity checks and negative controls for the long-movie bounds."""
from bounds import ROOT, S, Q, box, T, trig, exp, log, c, check
from upper import evaluate
from dual import normalized, intervals, GRID, CUTS
import json


def controls():
    data=json.loads((ROOT/"witness.json").read_bytes())
    def rejected(call):
        try:
            call()
        except AssertionError:
            return True
        raise AssertionError("invalid input accepted")
    assert rejected(lambda:normalized([-1,1],100))
    assert rejected(lambda:normalized([1,1],2))
    assert rejected(lambda:evaluate(64,[1,1],["1","1"]))
    assert rejected(lambda:evaluate(64,[1,2],["1","0"]))
    assert rejected(lambda:evaluate(64,[0],["1"]))
    # Each of the four excluded sets must actually be excluded.
    tr=trig(GRID)
    violations=[]
    for h,i in enumerate([1080,3460,7405,11300],1):
        assert CUTS[h-1]<i<CUTS[h]
        p=normalized(data["weights"][h],data["scale"])
        f=c(Q(i,GRID))-sum(d*(1-tr[j*i%GRID]) for j,d in enumerate(p))
        assert f.h<0
        violations.append({"row":h,"i":i,"F":f.show()})
    for i in range(GRID//2+1):
        count=sum(any(a<=i<=b for a,b in intervals(h,CUTS)) for h in range(1,5))
        assert count>=3
    # Check the folded probability using a finite DFT of the real-space kernel.
    n,ix,wt=data["trials"][0]
    co=trig(n)
    kernel=[]
    den=exp(Q(1,2))+exp(Q(-1,2))
    for i in range(n):
        t=Q(1,2)-Q(i,n)
        kernel.append((exp(t)+exp(-t))/den)
    a=exp(Q(1,n))
    err=0
    for j in range(n//2+1):
        d=sum(z*co[j*k%n] for k,z in enumerate(kernel))/n
        e=T*(a-1/a)/(n*(a+1/a-2*co[j]))
        assert d.l>0 and d.l<=e.h and d.h>=e.l
        err=max(err,(d-e).h,(e-d).h)
    assert 10**25*err<S
    for i in range(-30,31):
        u=Q(i,3)
        z=log(exp(u))-u
        assert z.l<=0<=z.h and z.h-z.l<S//10**28
    return {"negative_controls":5,"nonempty_violations":violations,
            "covered_nodes":GRID//2+1,"folded_DFT":n//2+1,"DFT_gap":str(Q(err,S)),
            "log_exp_roundtrips":61}


def diagnostics():
    rows=json.loads((ROOT/"movies.json").read_bytes())
    assert len(rows)==16
    summary=[]
    for i,key in enumerate(["five","star","two","thin"]):
        batch=rows[i*4:i*4+4]
        for k,a in enumerate(batch):
            assert a["layout"]==key and a["x"]==10**(5+k)
            assert len(a["peaks"])==9 and max(a["errors"])<1.e-12
            assert min(a["masses"])>0 and abs(sum(a["masses"])-1)<1.e-12
            for j,y,d,x,r in a["peaks"]:
                assert abs(abs(d-x)-r)<1.e-14
            assert max(z[-1] for z in a["peaks"])==a["peak_error"]
            if k:
                assert a["peak_error"]<batch[k-1]["peak_error"]
        summary.append([key,batch[0]["peak_error"],batch[-1]["peak_error"]])
    return summary


if __name__=="__main__":
    results=controls()
    results["diagnostic_endpoints"]=diagnostics()
    check("audit.json",results)
