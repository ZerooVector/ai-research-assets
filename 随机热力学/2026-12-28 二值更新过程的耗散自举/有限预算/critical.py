"""Locate the three-phase saddle for candidate generation."""
import mpmath as mp
import json
from pathlib import Path

def equations(x,y,z,A,B,m,K,u,v,w,b,c,e):
    a=mp.mpf(19)/21
    G=lambda t:-2*t-a*(1+t*t)
    t=lambda x:1-a*x
    H=lambda v:1/v-1-mp.log(v)
    D=lambda s:s+1/s-2
    df=lambda y:-2*(1+a*y)
    j=lambda y,v:t(y)*(v-1)
    def leaf(y,v):
        p=G(y)/(x-y)
        q=1-j(y,v)/p
        return (G(y)*A-t(y)*D(v)-p*D(q)-m*y-K,
                H(v)-H(q)-B-(y-x)*A,
                df(y)*A+a*D(v)+j(y,v)*A-(df(y)+p)/(x-y)*D(q)-m)
    def dx(y,v):
        p=G(y)/(x-y)
        return p/(x-y)*D(1-j(y,v)/p)-j(y,v)*A
    return (G(x)*A-t(x)*D(u)-m*x-K,H(u)-B,*leaf(y,v),*leaf(z,w),
            b+c+e-1,b*x+c*y+e*z,b*j(x,u)+c*j(y,v)+e*j(z,w),
            b*G(x)+c*(G(y)+(y-x)*j(y,v))+e*(G(z)+(z-x)*j(z,w)),
            b*(df(x)*A+a*D(u)-m)+c*dx(y,v)+e*dx(z,w))

def solve():
    init=(-.5173,-1.1524,1.0033,-17.0898,15.8736,46.4436,7.90285,.070328,.045864,23.143,.3125,.245,.4425)
    mp.mp.dps=80
    root=mp.findroot(equations,init)
    return root

if __name__=='__main__':
    vals=solve()
    for a,b in zip('xyzABmKuvwbce',vals):
        print(a,mp.nstr(b,55))
    print('value',mp.nstr(vals[6]*7/20,55))
