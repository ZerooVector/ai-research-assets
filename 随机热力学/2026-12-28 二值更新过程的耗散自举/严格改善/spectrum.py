"""Optional diagnostic for the joint spectral inequality. No floating certificates."""
import json
import sys
from math import log,atan,pi,floor,fsum
import numpy as np
from scipy.linalg import null_space,eigvalsh
from trees import main


def check(flow,pi0):
    F=np.array(flow,dtype=float)
    p=np.asarray(pi0,dtype=float)
    p/=p.sum()
    n=len(p)
    d=n-1
    J=np.diag(1/np.sqrt(p))
    H=J@(np.diag(F.sum(axis=1))-F)@J
    V=null_space(np.sqrt(p)[None,:])
    S=V.T@H@V
    Z=(S+S.T)*.5
    B=(S-S.T)*.5
    vals=np.linalg.eigvals(S)
    assert min(vals.real)>0
    r=np.sort(abs(vals.imag/vals.real))[::-1]
    sigma=np.sort(abs(eigvalsh(1j*B,Z)))[::-1]
    slack=(np.cumsum(np.log1p(sigma**2))-np.cumsum(np.log1p(r**2)))
    assert slack.min()>-2e-9
    lhs=fsum(x*atan(x) for x in r)
    rhs=d*(1+log(d))
    assert lhs<=rhs
    res=[]
    for t in np.linspace(0,1,51):
        a=np.log1p((r*t)**2).sum()*.5
        b=np.linalg.slogdet(Z+t*B)[1]-np.linalg.slogdet(Z)[1]
        res.append([a,b,min(d*log(1+t),d*d*t*t/2)])
        assert b>=a-1e-8 and b<=res[-1][2]+1e-8
    return dict(occupations=p.tolist(),spectrum=[[v.real,v.imag] for v in vals],
        lhs=lhs,rhs=rhs,prefix_min=float(slack.min()),t01=res[-1])


def data():
    rows=[]
    for i,z in enumerate(main()):
        n=len(z["traffic"])
        for trial in range(2):
            x=[(j+1)**(3*trial) for j in range(n)]
            rows.append(dict(id=i,trial=trial,**check(z["traffic"],x)))
    rings=[]
    for n in (8,32,128,512,2048,8192,32768,131072):
        d=n-1
        r=[1/np.tan(pi*j/n) for j in range(1,(n+1)//2)]
        v=2*fsum(x*atan(x) for x in r)
        k=fsum(floor(n/j)-1 for j in range(1,(n+1)//2))
        # n/j here is rational; the largest n is a power of two.
        rings.append(dict(n=n,angle_sum=v,angle_ratio=v/(n*log(n)),
                          extra_rows=int(k),bound=d*(2+log(d))))
        assert k<=rings[-1]["bound"]
    return dict(cases=rows,rings=rings)


if __name__=="__main__":
    if sys.argv[1:]:
        raise SystemExit("python -B spectrum.py")
    print(json.dumps(data(),indent=1))
