"""Check the whole transfer of an exact correction, including Jordan blocks."""
import sys
import json
from budget import retain
from rational import (Q,zeros,eye,dot,act,mul,transpose,plus,scale,outer,
                      projector,block,times,vec,dual,inv,decimals)


def min_edge(a):
    return min(x for i,row in enumerate(a) for j,x in enumerate(row) if i!=j)


def basis():
    # Two real modes, two pairs of complex modes on squares.
    k=11
    a=[[1,-1,0],[1,1,-2]]
    b=[[1,0,-1,0],[0,1,0,-1]]
    cols=[x+[0]*8 for x in a]+[[0]*3+x+[0]*4 for x in b]+[[0]*7+x for x in b]
    U=transpose(cols)
    T=[dual(x) for x in cols]
    assert mul(T,U)==eye(6)
    A=scale(-2,eye(2))
    B=[[-3,1],[-1,-3]]
    A=block(block(A,B),B)
    H=scale(-2,plus(eye(3),scale(-1,projector([1]*3))))
    # A 4-cycle plus uniform resetting. Outgoing rates in both directions positive.
    G=scale(Q(1,2),plus(projector([1]*4),scale(-1,eye(4))))
    for i in range(4):
        G[i][(i+1)%4]+=Q(7,4)
        G[i][(i-1)%4]+=Q(3,4)
        G[i][i]-=Q(5,2)
    K=block(block(H,G),G)
    P=block(block(projector([1]*3),projector([1]*4)),projector([1]*4))
    K=plus(K,scale(Q(1,10),plus(projector([1]*k),scale(-1,P))))
    assert mul(K,U)==mul(U,A)
    E=zeros(6,6)
    for i,j,v in [(0,1,1),(2,4,-1),(3,5,-1),(1,4,2)]:
        E[i][j]=Q(v,1000)
    K=plus(K,mul(mul(U,E),T))
    A=plus(A,E)
    assert mul(K,U)==mul(U,A) and min_edge(K)>0
    assert act(transpose(K),[1]*k)==act(K,[1]*k)==[0]*k
    return K,U,T,A


def verify_fast(speeds):
    L=Q(4,3)
    M=Q(2)
    rho=(L-1)*M*M/(M-1)/(L*L)
    c=L*L*(M-1)/(M-L)
    epsilon=Q(1,200)
    s=epsilon*(M-L)
    h=M-L-s
    K,U,T,B=basis()
    k=len(K)
    p=len(speeds)+1
    n=k+p
    fast=[[0]*k+[1]*(p-j-1)+[-(p-j-1)]+[0]*j for j in range(p-1)]
    assert all(dot(a,b)==0 for i,a in enumerate(fast) for b in fast[:i])
    assert all(sum(row)==0 for row in fast)
    W=plus(*(scale(-(D-L-h),projector(q[k:])) for D,q in zip(speeds,fast,strict=True)))
    aa=plus(K,scale(-s,projector([1]*k)))
    G=[row+[s/p]*p for row in aa]+[[h/k]*k+row for row in plus(W,scale(-h,eye(p)))]
    pi=[(1-epsilon)/k]*k+[epsilon/p]*p
    S=plus(G,scale(-L,eye(n)))
    A=plus(B,scale(-L,eye(len(B))))
    U=U+zeros(p,6)
    T=[row+[0]*p for row in T]
    assert min_edge(S)>0 and act(G,[1]*n)==[0]*n
    assert act(transpose(G),pi)==[0]*n and mul(S,U)==mul(U,A)
    for D,v in zip(speeds,fast,strict=True):
        assert act(S,v)==times(-D,v)
    # Use z and rho/z instead of sqrt(rho), avoiding irrational arithmetic.
    z=Q(7,8)
    X0=[1-z]*k+[1+z*(1-epsilon)/epsilon]*p
    yfrac=[1+rho/z*epsilon/(1-epsilon)]*k+[1-rho/z]*p
    Y0=[c*w*y for w,y in zip(pi,yfrac,strict=True)]
    e0=-Q(1,10**7)
    b=[2,1,-1,1,3,-2]
    d=times(Q(1,10**8),[1,-3,2,1,-2,1])
    residue=times(Q(1,10**9),[1,-3,2])
    gamma=Q(1,500)
    X=vec(X0,times(gamma,vec(act(U,b),*fast)))
    xi=act(transpose(T),d)
    Y=vec(Y0,times(e0,pi),times(1/gamma,xi),
          *(times(v/gamma,dual(f)) for v,f in zip(residue,fast,strict=True)))
    assert min(X)>0 and min(Y)>0
    # Identical moments up to the order of the combined linear recurrence.
    y=x=X
    zeta=b
    count=n+2+len(b)+len(speeds)
    ms=[]
    for j in range(count):
        actual=dot(Y,x)
        exact=(c+e0)*(-L)**j-c*rho*(-M)**j+dot(d,zeta)
        exact+=sum(q*(-D)**j for q,D in zip(residue,speeds,strict=True))
        assert actual==exact
        if j<3:
            ms.append(actual)
        x=act(S,x)
        zeta=act(A,zeta)
    H=inv(scale(-1,S))
    a=act(H,X)
    b0=act(transpose(H),Y)
    assert min(a)>0 and min(b0)>0
    assert dot(Y,a)==dot(b0,y)
    # Reverse one fast perturbation. The scalar density must change at time zero.
    other=vec(Y,times(-2*residue[0]/gamma,dual(fast[0])))
    assert min(other)>0 and dot(other,X)-dot(Y,X)==-2*residue[0]
    return decimals(dict(fast=speeds,states_in_correction=n,n_moments=count,
        first_three=ms,min_entry=min(X),min_second_cut=min(Y),min_rate=min_edge(S),
        total_mass=dot(Y,a),wrong_sign_change=-2*residue[0],S=S,X=X,Y=Y,
        matrix=A,column=b,row=d,poles=[L,M],slow_shift=e0,residues=residue))


def main():
    return [verify_fast(v) for v in ([9,10,15],[10**3,10**8,10**12],
                                     [10**6,10**6+1,10**6+2])]


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise SystemExit("python -B repair.py [--write]")
    out=main()
    retain("repair.json",json.dumps(out,indent=1)+"\n",bool(sys.argv[1:]))
    for r in out:
        print(r["fast"],r["n_moments"],r["wrong_sign_change"])
