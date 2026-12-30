"""Exact transfer and positivity controls on a zero-cut two-pole system."""
from fractions import Fraction as F
import json
from pathlib import Path
import sys
from actual import local,FILES
from copy import deepcopy
ROOT=Path(__file__).resolve().parent


def eye(n):
    return [[F(i==j) for j in range(n)] for i in range(n)]


def scale(x,A):
    return [[x*t for t in r] for r in A]


def plus(*As):
    return [[sum(t) for t in zip(*rows,strict=True)] for rows in zip(*As,strict=True)]


def mul(A,B,*rest):
    C=[[sum(x*y for x,y in zip(r,c,strict=True)) for c in zip(*B)] for r in A]
    return mul(C,*rest) if rest else C


def inv(A):
    n=len(A)
    B=[list(map(F,r))+v for r,v in zip(A,eye(n))]
    for i in range(n):
        j=next(k for k in range(i,n) if B[k][i])
        B[i],B[j]=B[j],B[i]
        B[i]=[v/B[i][i] for v in B[i]]
        for j in range(n):
            if j!=i:
                B[j]=[y-B[j][i]*x for x,y in zip(B[i],B[j])]
    return [r[n:] for r in B]


def res(S,z):
    return inv(plus(scale(z,eye(len(S))),scale(-1,S)))


def block(S,L,R,D):
    return [list(row)+list(c) for row,c in zip(S,L)]+[R[0]+[D]]


def physical(S,X,Y):
    # rational similarity after normalized clones, aggregator scaling sqrt(2)
    # on old unsplit states in orthogonal physical representation.
    M=[[1,0,0,0],[0,1,0,1],[0,1,0,-1],[0,0,1,0]]
    A=mul(M,S,inv(M))
    x=mul(M,X)
    y=mul(Y,inv(M))
    off=[v for i,r in enumerate(A) for j,v in enumerate(r) if i!=j]
    return min(off),min(r[0] for r in x),min(y[0]),A,x,y


def run(fix):
    S=[[F(-13,2),F(13,2),0],[1,F(-17,6),F(4,3)],[0,F(1,2),F(-5,2)]]
    X=[[0],[F(1,2)],[2]]
    Y=[[0,F(5,6),F(1,6)]]
    I=eye(3)
    D=100
    eta=F(1,64)
    w=eta**2
    if fix:
        k=w/F(D*D)
        p=plus(mul(S,S),scale(4,S),scale(F(13,4),I))
        S=plus(S,scale(k,mul(p,res(S,1))))
        T=eye(3)
        T[0][1]=k/50
        T[1][0]=-k/50
        S,X,Y=mul(T,S,inv(T)),mul(T,X),mul(Y,inv(T))
    V=[[0],[0],[1]]
    W=mul([[0,0,1]],inv(plus(S,scale(D,I))))
    d=D+w*mul(W,V)[0][0]
    U=mul(inv(plus(S,scale(d,I))),V)
    K=block(plus(S,scale(-w,mul(V,W))),scale(eta,V),[[0,0,eta]],-D)
    J=block(I,scale(-eta,U),scale(eta,W),1-w*mul(W,U)[0][0])
    diag=block(S,[[0]]*3,[[0,0,0]],-d)
    assert mul(K,J)==mul(J,diag)
    checks=0
    for tau in [F(0),F(1,20),-F(1,20)]:
        col=mul(J,X+[[eta*tau]])
        row=mul([Y[0]+[0]],inv(J))
        assert col[:3]==plus(X,scale(-w*tau,U))
        assert row[0][:3]==plus(Y,scale(-w,mul(Y,U,W)))[0]
        assert row[0][-1]==eta*mul(Y,U)[0][0]
        off,cutX,cutY,A,x,y=physical(K,col,row)
        if fix:
            assert min(off,cutX,cutY)>0
            assert min(v[0] for v in mul(res(A,0),x))>0
            assert min(mul(y,res(A,0))[0])>0
        else:
            assert off<0 and cutY<0
        for z in (0,1,2,3,7,11,21,100):
            G=mul(y,res(A,z),x)[0][0]
            assert isinstance(G,F) and G==(3*z+13)*F(1,4*z*z+16*z+13)
            checks+=1
    return {"fixed":fix,"points":checks,"tau_last":"-1/20",
            "min_off":str(off),"min_X":str(cutX),"min_Y":str(cutY)}


def rejection():
    row=json.loads((ROOT.parent/FILES[1]).read_bytes())[0]
    par=json.loads((ROOT/"parameters.json").read_bytes())[0]
    local(row,par)
    bad=deepcopy(row)
    bad["P"],bad["N"]=bad["N"],bad["P"]
    wrong=deepcopy(par)
    wrong[3][-2]="0.1"
    def rejected(data,design):
        try:
            local(data,design)
        except AssertionError:
            return True
        raise AssertionError("invalid input accepted")
    return {"reversed_flows_rejected":rejected(bad,par),
            "slow_contrast_rejected":rejected(row,wrong)}


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("asserts required")
    r=[run(False),run(True),rejection()]
    p=ROOT/"controls.json"
    s=json.dumps(r,indent=1)+"\n"
    if sys.argv[1:]==["--write"]:
        p.write_text(s,encoding="utf8",newline="\n")
    else:
        assert not sys.argv[1:] and p.read_text(encoding="utf8")==s
    print("Zero-cut tests and negative controls passed.")
