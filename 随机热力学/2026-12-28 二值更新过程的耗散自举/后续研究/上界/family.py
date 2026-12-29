"""Finite interval checks valid for every subdivision count, using the same seed."""
from chain import read, Q, SCALE, a


def cells(y,L,K):
    h=[w-v for v,w in zip(y[:-2],y[1:-1])]
    h=[L*(2*h[0]-h[1])]+h+[2*h[-1]-h[-2]]
    return [(v,(b+c)/2,K*(c-b)) for v,b,c in zip(y,h,h[1:])]


z,m,p=read("public_witness.json",90)
r=[Q(round(SCALE*v/u),SCALE) for v,u in zip(p,m)]
X=cells(z,Q(8,5),Q(3,2))
R=cells(r,Q(1),Q(1,2))
assert len(X)==len(R)==89
assert min(b-abs(c) for v,b,c in X)>0
I=[(v-b/2+c/4,v+b/2+c/4) for v,b,c in X]
assert all(h<=l for (_,h),(l,_) in zip(I,I[1:]))
assert I[-1][1]<a<z[-1]<1/a
assert sum(w*h for w,(l,h) in zip(m,I))<0
assert all(Q(8,100)<v-abs(b)/2-abs(c)/4 and
           v+abs(b)/2+abs(c)/4<Q(13,100) for v,b,c in R)
assert (1-a/z[-1])*Q(13,8)<Q(1,5)
assert 1-a*I[-1][1]-Q(1,5)>Q(3,4)


def g(x):
    return -2*x-a*(1+x*x)


G=[min(g(l),g(h)) for l,h in I]
assert G[0]>0
floors=[]
separate=[]
for i in range(1,len(I)):
    l=I[i][0]
    raw=sum(m[k]*(G[k]+Q(3,4)*(l-I[k][1])) for k in range(i))
    separate.append(raw+m[i]*min(0,G[i]))
    past=sum(m[k]*min(g(y)+(Q(4,5)-a*I[k][1])*(l-y) for y in I[k]) for k in range(i))
    floors.append(past+m[i]*min(0,G[i]))
assert 0<min(separate)<Q(2,10**6)<min(floors)
print("Ordered cells, positive masses and bidirectional flows for every integer n>=2.")
print("Smallest lower bound after the first cell:",min(floors))
