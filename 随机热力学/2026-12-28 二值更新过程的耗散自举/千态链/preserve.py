"""Pinning the tail indexes for extending the chain."""
from growth import *
from enlarge import inverse
from scipy.interpolate import PchipInterpolator
def positions(m,n,cut=32,b=2):
    # preserve the first cut values, linearly resample thereafter
    a=np.linspace(0,1,n-cut)
    x=np.r_[np.arange(cut),cut+a*(m-cut-1)]
    if b>0:
        idx=np.linspace(0,1,n)
        x=np.arange(n)-(n-m)*idx**b
    return x
def generate(n,rec,cut,b):
    p,x,y=inverse(rec)
    m=len(p)//2
    L=n//2
    def part(a):
        n0=len(a)
        x=positions(n0,L-m+n0,cut,b)
        xp=np.arange(n0)
        return np.exp(PchipInterpolator(xp,np.log(a))(x)),np.gradient(x)
    def pair(a,offset,scale):
        l,r=a[:m-offset],a[-1:-(m-offset+1):-1]
        q,u=part(l);v,w=part(r)
        if scale:q*=u;v*=w
        if offset:return np.r_[q,a[m-1],v[::-1]]
        return np.r_[q,v[::-1]]
    weights=pair(p,0,True)
    z=pair(y,0,False)
    shape=np.log(z[:-1]/z[-1])
    edges=pair(np.diff(x),1,True)
    coord=np.r_[0,np.cumsum(edges)]
    return pack(weights,coord,shape[0],shape[1:]),1-np.arange(n-2)%2
if __name__=='__main__':
    rec=read("stage2/696.json")["proposal"]
    for n in [848,960,1152]:
        for cut,b in [(8,0),(32,0),(64,0),(128,0),(0,2),(0,3),(0,4)]:
            if (n-696)*b>n*.90:continue
            z,m=generate(n,rec,cut,b);d=obj(z,m,True,True)
            print(n,cut,b,d["E"],np.min(d["U"]),np.min(d["V"]),flush=True)
