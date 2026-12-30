"""Integer tensor-product Bernstein tests. All domains start as unit cubes."""
from itertools import product
from math import comb, factorial
from collections import Counter
from fractions import Fraction as Q

class Poly(dict):
    def __init__(self,n,src):
        super().__init__({k:v for k,v in src.items() if v})
        self.n=n

    def promote(self,v):
        if isinstance(v,Poly):
            assert v.n==self.n
            return v
        assert type(v)==int
        return Poly(self.n,{(0,)*self.n:v})

    def __add__(self,v):
        z=dict(self)
        for k,w in self.promote(v).items():
            z[k]=z.get(k,0)+w
        return Poly(self.n,z)

    __radd__=__add__

    def __neg__(self):
        return self*(-1)

    def __sub__(self,v):
        return self+v*(-1)

    def __rsub__(self,v):
        return self*(-1)+v

    def __mul__(self,v):
        z={}
        v=self.promote(v)
        for k,w in self.items():
            for h,t in v.items():
                e=tuple(a+b for a,b in zip(k,h))
                z[e]=z.get(e,0)+w*t
        return Poly(self.n,z)

    __rmul__=__mul__

    def __pow__(self,n):
        v=self.promote(1)
        for _ in range(n):
            v=v*self
        return v

    def diff(self,i):
        a={}
        for k,w in self.items():
            if k[i]:
                e=list(k);e[i]-=1
                a[tuple(e)]=k[i]*w
        return Poly(self.n,a)

    def at(self,*xs):
        assert len(xs)==self.n
        v=0
        for k,w in self.items():
            for x,j in zip(xs,k):
                w*=x**j
            v+=w
        return v

    def shape(self):
        return tuple(max(k[i] for k in self)+1 for i in range(self.n))


def variables(n):
    return [Poly(n,{tuple(int(i==j) for i in range(n)):1}) for j in range(n)]


def blocks(shape):
    # For each axis, index its fibers.
    stride=1
    ss=[]
    for i in reversed(range(len(shape))):
        ss.append(stride)
        stride*=shape[i]
    res=[]
    for width,k in zip(shape,ss[::-1]):
        res.append([tuple(range(i,i+width*k,k)) for left in range(0,stride,width*k)
                    for i in range(left,left+k)])
    return res


def convert(poly):
    shape=poly.shape()
    fib=blocks(shape)
    A=[poly.get(k,0) for k in product(*(range(n) for n in shape))]
    for N,F in zip(shape,fib):
        n=N-1
        T=[[comb(i,j)*factorial(j)*factorial(n-j) for j in range(i+1)] for i in range(N)]
        for f in F:
            v=[A[j] for j in f]
            for i,lst in zip(f,T):
                A[i]=sum(a*b for a,b in zip(v,lst))
    return A,shape,fib


def halves(A,F):
    """de Casteljau at 1/2, rescaled uniformly by 2**degree."""
    L=[0]*len(A)
    R=L.copy()
    n=len(F[0])-1
    for f in F:
        t=[A[j] for j in f]
        for j in range(n+1):
            L[f[j]]=t[0]<<(n-j)
            R[f[n-j]]=t[-1]<<(n-j)
            t=[a+b for a,b in zip(t,t[1:])]
    return L,R


def certify(name,poly,limit=160,guard=None,holes=()):
    A,shape,F=convert(poly)
    if guard:
        G,gs,GF=convert(guard)
    else:
        G=None
    info=Counter()
    coord=[(0,1,1)]*len(shape)
    def walk(V,level,box,g):
        if g is not None and min(g)>=0:
            info[-1]+=1
            return
        if min(V)>=0:
            info[level]+=1
            return
        for k,area in enumerate(holes):
            if all(i*c>=a*n and j*c<=(a+1)*n for (i,j,n),(a,c) in zip(box,area,strict=True)):
                info[-2-k]+=1
                return
        if level>=limit or max(V)<0:
            raise ValueError((name,level,[(u/w,v/w) for u,v,w in box],"guard",g is not None))
        axis=level%len(shape)
        l,r=halves(V,F[axis])
        x,y,w=box[axis]
        gl,gr=halves(g,GF[axis]) if g is not None and axis<len(GF) else (g,g)
        for val,ends,side in [(l,(2*x,x+y,2*w),gl),(r,(x+y,2*y,2*w),gr)]:
            B=box[:];B[axis]=ends
            walk(val,level+1,B,side)
    walk(A,0,coord,G)
    print(name,shape,sum(info.values()),max(info),flush=True)
    return {"name":name,"degrees":[d-1 for d in shape],"leaves":sum(info.values()),
            "depth":max(info),"histogram":[[i,n] for i,n in sorted(info.items())]}
