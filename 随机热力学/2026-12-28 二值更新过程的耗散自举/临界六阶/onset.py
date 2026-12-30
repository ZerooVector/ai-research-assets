"""Independent checks of the onset and the conversion to the original parameters."""
from pathlib import Path
import json
import sys
from closed_interval import I,ONE,UNIT,iv,exponential
from currents import L as scaled_atanh


def point(z):
    p = exponential(z/2)
    E = p.sq()
    k = ((2*E-2-2*z-z.sq())/(E-1/E-2*z)).sqrt()
    y = (p-k)/(p+k)
    b = (k.sq()-1)/(k.sq()+1)
    h = 2*y/b
    root = (h.sq()-4*y.sq()).sqrt()
    x = 1+(h-root)/2
    m = 1+(h+root)/2
    R = m/x
    G = (1-y.sq())/x
    H = y*z+4*y.sq()/G
    assert (((1-y)/(1+y)).sq()*E-k.sq()).a<=0<=(((1-y)/(1+y)).sq()*E-k.sq()).b
    for gap in [G-1-R+m,R-(k+1)*(p-1)/((k-1)*(p+1)),
                1-G-y*(p-1)/(p+1),
                x-1-y*(k-1)/(k+1),
                2*y.sq()*(2+2*y.sq()+4*y/b+(y/b+1-(1+R)*x/2)*
                           (1-y.sq())*z/y-2*R*x.sq())/((1-y.sq())*x)]:
        assert gap.a<=0<=gap.b and gap.b-gap.a<UNIT//10**19
    return y,h,x,R,G,H


def samples():
    def outward(v):
        q = UNIT//10**15
        return [v.a//q,-((-v.b)//q)]
    out = []
    for num in (1,4,8,12,16,20,24,28,32,36,40,48,56,64,72,76,79):
        a = iv(num)/80
        l,r = ONE/32,iv(16)
        assert point(l)[0].b<a.a and point(r)[0].a>a.b
        for _ in range(64):
            m = (l+r)/2
            y = point(m)[0]
            if y.b<a.a:
                l=m
            elif y.a>a.b:
                r=m
            else:
                break
        z = I(l.a,r.b)
        assert z.b-z.a<UNIT//10**17
        # h(critical) = 2a / b(z(a)), with b increasing.
        k0 = point(l)
        k1 = point(r)
        h = I((a*k1[1]/k1[0]).a,(a*k0[1]/k0[0]).b)
        rec = {"a_times_80":num,"z":outward(z),"h":outward(h)}
        for j,t in enumerate(("L","M_over_L","G","H"),2):
            rec[t] = outward(I(min(k0[j].a,k1[j].a),max(k0[j].b,k1[j].b)))
        out.append(rec)
    return out


def original(a,h):
    b=2*a/h
    z=4*a*scaled_atanh(a)+2*b*scaled_atanh(b)
    H=h-2*a
    B=2/H-z/(2*a)-2/(1-a.sq())
    val=-8*a/H.sq()-2*(1-a)*B/(1+a)-(1-a).sq()*B.sq()/2
    E=exponential(z)
    N,D=2*E-2-2*z-z.sq(),E-1/E-2*z
    g=val-(1-a).sq()*(N-(1+b)*D/(1-b))/(8*a.sq())
    assert g.a<=0<=g.b and g.b-g.a<UNIT//10**14
    return val/(8*a.sq())


def examples():
    entries = []
    for aa,h0 in (("0.1",3),("0.1","3.3"),("0.5",4),("0.5","4.3"),
                  ("0.5","4.4"),("0.7","4.9"),("0.7",5),("0.9","5.5"),("0.9","5.6")):
        a,h = iv(aa),iv(h0)
        q = original(a,h)
        M,L = 1+(h+(h.sq()-4*a.sq()).sqrt())/2,1+(h-(h.sq()-4*a.sq()).sqrt())/2
        r = M/L
        assert q.a*q.b>0
        entries.append({"a":aa,"h":str(h0),"Q_star_scaled":[q.a,q.b],
                        "M_over_L_scaled":[r.a,r.b],"condition_met":q.b<0})
    return entries


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("usage: python -B onset.py [--write]")
    data = {"curve_scale":10**15,"curve":samples(),
            "example_scale":UNIT,"examples":examples()}
    path = Path(__file__).resolve().with_suffix(".json")
    if sys.argv[1:]:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8",newline="\n")
    assert json.loads(path.read_bytes()) == data
    print("Onset identities and",len(data["examples"]),"signed examples verified.")
