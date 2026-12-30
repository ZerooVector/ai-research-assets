"""Independent first- and second-order identities in the path and paw tests."""
from pathlib import Path
import json
import sys
from sympy import Matrix, symbols, zeros, expand, simplify, eye, factor
ROOT=Path(__file__).resolve().parent


def unit(i,j):
    return eye(4)[:,i]*eye(4)[j,:]


def R(i,j):
    return unit(i,j)-unit(j,i)


def comm(A,B):
    return A*B-B*A


def check(X):
    assert all(expand(v)==0 for v in X),X


def margins():
    a,b,c=symbols("a b c",positive=True)
    J,L,I,K=range(4)
    S=Matrix([[symbols("z%d"%i) if i==j else [a,b,c][min(i,j)] if abs(i-j)==1 else 0
               for j in range(4)] for i in range(4)])
    chords=[(0,2),(1,3),(0,3)]
    def changes(A):
        M=comm(A,S)
        return [M[i,j] for i,j in chords]
    assert changes(R(J,L))==[b,0,0]
    assert changes(R(K,I))==[0,b,0]
    assert changes(R(K,L))[2]==a
    assert changes(R(I,L)+R(I,K))[2]==0
    u,h,z=symbols("u h xi")
    V=eye(4)[:,I]+u*eye(4)[:,J]
    M=h*comm(R(J,L),S)-V*V.T
    assert [M[i,j] for i,j in chords]==[b*h-u,0,0]
    slopes=[]
    for Q in (unit(I,J),unit(J,I)):
        A=u*(-unit(I,J)+z*Q)
        B=V*V.T*S+comm(A,S)
        f,g=map(factor,[B[J,K],B[K,J]])
        assert B[L,K]==B[K,L]==0
        if Q[I,J]:
            check([f-u*c,g-u*c*(1-z)])
        else:
            check([f-u*c*(1+z),g-u*c])
        slopes.append([str(f),str(g)])
        D=B.subs(z,0).diff(u).subs(u,0)
        check(D-D.T)
    return S,slopes


def cuts():
    a,b,x,y,A,B,X,Y,l,t,h,U=symbols("c_i b_i X_i Y_i c_j b_j X_j Y_j x_l c_l b_l U")
    v=Matrix([U,0,1,0])
    order=-U*unit(2,0)
    C=Matrix([A,t,a,0])
    H=Matrix([[B,h,b,0]])
    cut=Matrix([X,l,x,0])
    back=Matrix([[Y,l,x,0]])
    delta=-U*X
    q=eye(4)[:,2]
    linear=lambda z:z.diff(U).subs(U,0)
    check(linear(order*C)+A*q)
    check(linear(-H*order-H*v*v.T)+B*q.T)
    check(linear(order*cut-delta*v))
    check(linear(-back*order-back*v*v.T)+Y*q.T)
    def center(m,n,p,r):
        return (m*l+t*r-n*l-h*p)*(r-p)/l-(t-h)*(r*r-p*p)/(2*l)
    obj=center(a+U*A,b+U*B,x,x+U*Y)
    assert simplify(linear(obj)-(a-b)*Y)==0
    return str(factor(obj))


def triangle_tail():
    A,B,C,X,Y,Z=symbols("A B C X Y Z",positive=True)
    V=Matrix([0,1,1,-(X+Y)/Z])
    S=Matrix([[0,A,B,C],[A,0,1,0],[B,1,0,0],[C,0,0,0]])
    H=R(0,1)+R(0,2)
    assert (V.T*Matrix([0,X,Y,Z]))[0].simplify()==0
    for n in (1,2):
        check([-V[n]*V[3]-(X+Y)/Z,comm(H,S)[n,3]+C])
    return "two strictly positive margins for 0 < epsilon < (X+Y)/(Z C)"


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("no -O")
    S,slopes=margins()
    result={"path":str(S),"third_chord":slopes,"center_hessian":cuts(),"tail":triangle_tail()}
    p=ROOT/"rotations.json"
    s=json.dumps(result,indent=1)+"\n"
    if sys.argv[1:]==["--write"]:
        p.write_text(s,encoding="utf8",newline="\n")
    else:
        assert not sys.argv[1:] and p.read_text(encoding="utf8")==s
    print("Path and triangle controls passed.")
