"""Independent per-size search using the smaller of the two boundary amplitudes."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from path_search import obj, pack
from search_small import encode


def chart(z, mask):
    return obj(z,mask,chart=True)


def inverse(rec):
    p = np.array(rec['mass'],float)
    p /= p.sum()
    h = np.array(rec['spacing'],float)
    x = np.r_[0,np.cumsum(h)]
    m = np.array(rec['to_U'])
    z = pack(p,x,np.log(float(rec['tilt'])),np.array(rec['fast'],float))
    d = obj(z,m,True)
    y = np.minimum(d['U'],d['V'])/np.sqrt(p)
    return d['p'],d['x'],y


def seed(n,rec):
    p,x,y = inverse(rec)
    size = len(p)//2
    assert len(p)==2*size and n%2==0
    def grow(arr):
        seg = [np.interp(np.linspace(0,1,n//2),np.linspace(0,1,size),
                         np.log(b)) for b in np.split(arr,2)]
        return np.exp(np.hstack(seg))
    mass = grow(p)
    w = grow(y)
    shape = np.log(w[:-1]/w[-1])
    edges = np.split(np.diff(x),[size-1,size])
    lens = []
    for b in [edges[0],edges[2]]:
        seg = np.interp(np.linspace(0,1,n//2-1),np.linspace(0,1,size-1),np.log(b))
        lens.append(np.exp(seg)*(size-1)/(n//2-1))
    coords = np.r_[0,np.cumsum(np.r_[lens[0],edges[1],lens[1]])]
    mask = 1-np.arange(n-2)%2
    return pack(mass,coords,shape[0],shape[1:]), mask


def grow(n,rec,nit=2000):
    z,m = seed(n,rec)
    res = minimize(chart,z,args=(m,),method='BFGS',jac=True,
                   options=dict(maxiter=nit,gtol=2e-9))
    d = obj(res.x,m,True,chart=True)
    zz = pack(d['p'],d['x'],d['eta'],d['w'])
    print(n,res.nit,res.message,res.fun,abs(res.jac).max(),
          min(d['U'].min(),d['V'].min()),flush=True)
    return encode(zz,m)


if __name__=='__main__':
    rec = json.loads(Path('proposal.json').read_bytes())[-1]
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=False)
    for n in map(int,sys.argv[2:]):
        rec = grow(n,rec,nit=4000)
        (out/f"{n}.json").write_text(json.dumps(rec,indent=2)+'\n',encoding="utf8",newline="\n")
