"""Two-component check: node inequalities and unordered observable edges."""
import json
from math import isqrt
import sys
from check import Q, HERE, knots, cone, rounded, S


def check(file,eps):
    a0 = json.loads(file.read_bytes(),parse_float=Q)
    g = a0["gamma"]
    assert 0 < g < 1
    a,lam,d,om,x,A,B,H,du,dv,dk,clips,repairs = knots(a0)
    u,w,c,m,k,D,L,M = [rounded(a0["values"][key]) for key in "uwcmkDLM"]
    assert D>0
    if not a0["inward"]:
        L = Q(0)
    G,J = [[rounded(y) for y in a0[key]] for key in ("G","J")]
    assert len(x) == len(G) == len(J)
    U,V,K = [], [], []
    def down(x):
        return (x*S)//1
    for i,y in enumerate(x):
        U.append(down((B[i]+u+w*y-H[i]/2-du[i]-G[i])/g))
        V.append(down((A[i]*(y+d)-B[i]+c-H[i]/2-dv[i]-J[i])/g))
        K.append(down((A[i]*(lam*y-d-a)+m*y+k+om*H[i]-dk[i]+eps)/g))
    node = edge = 0
    for i,xi in enumerate(x):
        for j in range(i,len(x)):
            cross = xi*x[j]
            l = down(((G[i]+G[j])/2+M*cross+eps)/(1-g))
            r = down(((J[i]+J[j])/2+eps)/(1-g))
            for t,v in [(l,r),(r,l)]:
                count, _ = cone(2*t,2*v,0)
                edge += count
            if a0["inward"]:
                uu,vv = (U[i]+V[j])//2,(V[i]+U[j])//2
                kk = (K[i]+K[j])//2+down(L*cross/g)
            elif i==j:
                uu,vv,kk = U[i],V[i],K[i]
            else:
                continue
            assert kk>=0
            R = isqrt(kk*down(D/g))
            for t,v in [(uu,vv),(vv,uu)]:
                count, _ = cone(2*t,2*v,2*R)
                node += count
    b = -k-u-c-w*a-D*(1-a*a)+L-M-3*eps
    return dict(file=file.name,node=node,edge=edge,bound=str(b),eps=str(eps),floor_12=int(b*10**12))


if __name__ == "__main__":
    rows = []
    for path in sorted(HERE.glob("edge_[0-9]*.json")):
        result = check(path,Q(1,10**6))
        print(result, flush=True)
        rows.append(result)
    data = json.dumps(rows,indent=2)+"\n"
    out = HERE/"edge_bounds.json"
    if "--write" in sys.argv:
        out.write_text(data, encoding='utf8', newline='\n')
    assert rows and data==out.read_text(encoding="utf8")
