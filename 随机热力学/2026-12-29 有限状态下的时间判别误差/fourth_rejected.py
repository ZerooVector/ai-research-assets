"""Preserve an incorrect fourth-order trial as a negative control."""
from arith import F,ROOT,emit,shown
from fourth import anchor,features,Iv,tanh
import json


def run():
    u = Iv(*tanh(F(1)))
    d = u+1-u**2
    L = d*(1-u**2)/(2*u)
    es,_,_,w,y = anchor(4)
    _,_,_,m,c,A,B,H = features(es,w,y)
    old = -18*m-12*L*(u*u+F(1,3))/(1-u*u)*c+F(3,2)*L*(A-B)
    data = json.loads((ROOT/"fourth.json").read_bytes())
    new = Iv(*map(F,data["even"][0]["v_one"]["1"]["equal"]))
    last = json.loads((ROOT/"four.json").read_bytes())["rows"][-1]
    assert F(last["x"])==F(1,4096)
    ratio = (Iv(*map(F,last["scaled_improvement"]))-12*m)/F(last["x"])
    assert abs(old-ratio).l>F(8,1000) and abs(new-ratio).r<F(1,10000)
    # Independent formal-series comparison at a finite rational pair (u,v).
    # The correct mass coefficient is twice the trial value.
    u,v = F(3,4),F(1)
    d = u+v*(1-u*u)
    L = d*(1-u*u)/(2*u)
    bad = -18*m-12*L*(u*u+F(1,3))/(1-u*u)*c+F(3,2)*L*(A-B)
    sample = json.loads((ROOT/"fourth_audit.json").read_bytes())["formal"][0]
    assert F(sample["u"])==u and F(sample["v"])==v and sample["clock"]=="equal"
    diff = Iv(*map(F,sample["ratio"]))-bad
    assert diff.l>0
    return dict(rejected=old.show(),correct=new.show(),finite_quotient=ratio.show(10),
                formal_residual=diff.show(13))


if __name__=="__main__":
    emit("fourth_rejected.json",run())
