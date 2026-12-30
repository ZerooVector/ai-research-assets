"""Two rational evaluations of the continuum integral, no floating point."""
from fractions import Fraction as Q
from pathlib import Path
from math import comb
import json
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent/"临界六阶"
sys.path.insert(0,str(OLD))
from ceiling import exact, TESTS

K,L = Q(512,729),Q(256,81)


def add(*polys):
    out = {}
    for p in polys:
        for j,q in p.items():
            out[j] = out.get(j,Q(0))+q
    return {i:q for i,q in out.items() if q}


def mul(p,q):
    r = {}
    for i,v in p.items():
        for j,w in q.items():
            r[i+j]=r.get(i+j,Q(0))+v*w
    return r


def diff(p):
    return {i-1:i*v for i,v in p.items() if i}


def integrate(p):
    return sum(Q(2,i+1)*v for i,v in p.items() if i%2==0)


def rodrigues(n):
    return {n-2*k:Q((-1)**k*comb(n,k)*comb(2*n-2*k,n),2**n) for k in range(n//2+1)}


def direct(r,eta,C,coeff,N=1200):
    # Divide by 1-eta*x*x first and integrate a single scalar series last.
    p = add(*(mul({0:t},rodrigues(2*i)) for i,t in enumerate(coeff)))
    b = 9*r*eta
    U = {0:Q(1),2:Q(-1)}
    f = mul(U,p)
    y = add({0:Q(1)},mul({0:-b},p))
    H = mul(U,add({2:1/r},mul({0:r},mul(y,y))))
    v = add(mul({1:Q(1)},diff(H)),mul({0:Q(-1)},H),{0:-C})
    offset = integrate(mul(diff(H),diff(H)))
    if not eta:
        assert b==0
        val = Q(3,2)*K**2/(16*L)*offset
        return val,val
    rem = mul(v,v)
    q = {}
    while max(rem,default=0)>=2:
        i = max(rem)
        q[i-2] = -rem[i]/eta
        rem = add(rem,{i:-rem[i],i-2:-q[i-2]})
    assert set(rem)<={0} and rem.get(0,Q(0))>=0
    R = rem.get(0,Q(0))
    frac = sum(Q(2,2*i+1)*eta**i for i in range(N))
    err = 2*eta**N/((2*N+1)*(1-eta))
    base = Q(3,2)*(K*r*b/2*integrate(mul(diff(f),diff(f)))+
                    K*K/(16*L)*(offset+eta*(integrate(q)+R*frac)))
    return base,base+Q(3,2)*K*K/(16*L)*eta*R*err


def rounded(lo,hi,n=22):
    l,u=lo*10**n//1,-((-hi*10**n)//1)
    assert 0<l<=u<10**n
    return ["0."+str(v).zfill(n) for v in (l,u)]


def run():
    result = {}
    last=Q(1)
    high = ("degree48","1.3276519533160414","0.9084419343532507","-1.2585993121375092",[
        "0.0337810686940349","0.0247572663104717","0.0062417436539209","0.0022208972269965",
        "0.0009026293161895","0.0003939273698628","0.0001796931784834","0.0000844646470779",
        "0.0000405686209755","0.0000198033207663","0.0000097888485425","0.0000048870154956",
        "0.0000024594605165","0.0000012458752188","0.0000006344790032","0.0000003244785374",
        "0.0000001664432939","0.0000000855033078","0.0000000438794231","0.0000000223945895",
        "0.0000000112650455","0.0000000054779594","0.0000000024552618","0.0000000008650639"])
    for name,r,e,c,p in TESTS+[high]:
        args = Q(r),Q(e),Q(c),list(map(Q,p))
        lo,hi=direct(*args)
        x,y=exact(*args,terms=320)
        assert max(x,lo)<=min(y,hi)
        assert hi<last and hi-lo<Q(1,10**30)
        last=lo
        result[name]=dict(r=r,eta=e,C=c,legendre=p,polynomial_division=rounded(lo,hi),
                          geometric=rounded(x,y,12))
        print(name,rounded(lo,hi))
    assert hi<Q("0.05376448818423")
    old=json.loads((OLD/"large.json").read_bytes())["leading"]["gain"]
    assert Q(old[1])<lo and Q(old[0])>Q("0.05314373716810096")
    result["old_witness"] = old
    result["old_gap_ceiling"] = rounded(lo-Q(old[1]),hi-Q(old[0]))
    return result


if __name__=="__main__":
    if not __debug__ or sys.argv[1:] not in ([],["--write"]):
        raise RuntimeError("No flags or --write.")
    file = ROOT/"bounds.json"
    result=run()
    if sys.argv[1:]:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    assert result==json.loads(file.read_bytes())
