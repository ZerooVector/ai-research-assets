"""No quadrature data used. Validate signs and enclose a rational integral."""
from fractions import Fraction as Q
from pathlib import Path
import sys
import json

from poly import certificate
ROOT=Path(__file__).resolve().parent
K=Q(512,729)


def shift(a,sign,n):
    # 2^n P((s+sign)/2) by an in-place Horner shift
    m=len(a)
    b=[c<<(n-i) for i,c in enumerate(a)]
    for k in range(m-2,-1,-1):
        if sign==1:
            for j in range(k,m-1):
                b[j]+=b[j+1]
        else:
            for j in range(k,m-1):
                b[j]-=b[j+1]
    return b


def approx(p,q,depth=0,order=36,prec=140,tol=65):
    # interval of full width 2^-depth with local s in [-1,1].
    a=q[0]-sum(map(abs,q[1:]))
    if a>0:
        # h=2^-prec sum b_j s^j by integer series quotient with floors.
        b=[]
        for i in range(order+1):
            v=(p[i]<<prec) if i<len(p) else 0
            for j in range(1,min(len(q),i+1)):
                v-=q[j]*b[i-j]
            b.append(v//q[0])
        res=[v<<prec for v in p]+[0]*max(0,len(q)+len(b)-1-len(p))
        for i,v in enumerate(b):
            for j,z in enumerate(q):
                res[i+j]-=z*v
        delta=sum(abs(v) for v in res)
        if delta <= a<<(prec-tol):
            val=sum(Q(v,i+1) for i,v in enumerate(b) if i%2==0)/(1<<(depth+prec))
            rad=Q(delta,a<<(depth+prec))
            # sum enclosures on a uniform high-resolution integral grid
            grid=1<<126
            return [(val-rad)*grid//1],[-((rad-val)*grid//1)],[depth]
    if depth>=32:
        raise ArithmeticError("insufficient subdivision")
    n=max(len(p),len(q))-1
    samples=[approx(shift(p,s,n),shift(q,s,n),depth+1,order,prec,tol) for s in [-1,1]]
    return tuple(l+r for l,r in zip(*samples))


def integral(Pn,Qd,order=36,tol=65):
    # Integrate 0..1. Both polynomials are even. Use the Jacobian 1/2
    # by taking the uniform average on [-1,1].
    n=max(len(Pn.a),len(Qd.a))-1
    p=shift([v*Qd.d for v in Pn.a],1,n)
    q=shift([v*Pn.d for v in Qd.a],1,n)
    lo,hi,depth=approx(p,q,order=order,tol=tol)
    assert sum(1<<(max(depth)-d) for d in depth)==1<<max(depth)
    factor=K*Q(3,2)/(1<<126)
    return factor*sum(lo),factor*sum(hi),depth


def dec(x,n=20,upper=False):
    v=-((-x*10**n)//1) if upper else x*10**n//1
    return f"{v//10**n}.{v%10**n:0{n}d}"


def run():
    cases=json.loads((ROOT/"trials.json").read_bytes())
    previous=Q("0.05376448818423")
    witness=json.loads((ROOT.parent/"双向频谱"/"witness.json").read_bytes())
    out=[]
    for data in cases:
        p,q,tests,_=certificate(data)
        lo,hi,depth=integral(p,q)
        print(data["n"],dec(lo),dec(hi,upper=True),len(depth),max(depth),flush=True)
        lower,upper=map(Q,witness["366"]["gain"])
        assert 0<lower<upper<lo<=hi<previous and hi-lo<Q(1,10**18)
        previous=lo
        result=dict(n=data["n"],numerator_degree=len(p.a)-1,denominator_degree=len(q.a)-1,
                    floor_tests={key:dict(pieces=m,depth=d,lower=dec(lb,16))
                    for key,(m,lb,d) in tests.items()},
                    integral={"order":36,"tolerance_bits":65,"leaf_depths":depth},
                    upper_trial=[dec(lo),dec(hi,upper=True)],
                    distance_to_chain=[dec(lo-upper),dec(hi-lower,upper=True)])
        out.append(result)
    assert previous<Q("0.05326603821623")
    return out


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("no flags or --write")
    target=ROOT/"bounds.json"
    result=run()
    if sys.argv[1:]:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    assert result==json.loads(target.read_bytes())
