from critical import solve
import numpy as np
import sympy as sp
from scipy.optimize import linprog
from stars import G,H,a

def originate():
    x0,y0,z0,A,B,m,K,u,v,w,b,c,e=map(float,solve())
    x,y,al,be,mu,a2,b2,m2,d,f=sp.symbols('x y al be mu a2 b2 m2 d f')
    AA=A+al*(x-x0)+a2*(x-x0)**2
    BB=B+be*(x-x0)+b2*(x-x0)**2
    mm=m+mu*(x-x0)+m2*(x-x0)**2
    def D(Y,j):
        return j+1/j-2+(1-j)*(Y-H(j))+.5*j*j/(1+j)*(Y-H(j))**2
    S=G(x)*AA-move(mm,x)-K-(1-a*x)*D(BB,u)
    def leaf(y0,v):
        p=G(y0)/(x0-y0)
        q=1-(1-a*y0)*(v-1)/p
        W=(x-y)*(H(q)/(x0-y0)+d*(x-x0)+f*(y-y0))
        T=BB+(y-x)*AA+W
        R=G(y)*AA-mm*y-K-(1-a*y)*D(T,v)-G(y)/(x-y)*D(W,q)
        return R
    coeff=[]
    for y1,expr in [(x0,S),(y0,leaf(y0,v)),(z0,leaf(z0,w))]:
        mat=[expr.diff(x),expr.diff(x,x),expr.diff(x,y),expr.diff(y,y)]
        pts=[sp.expand(j.subs({x:x0,y:y1})) for j in mat]
        coeff.append([sp.lambdify((al,be,mu,a2,b2,m2,d,f),p) for p in pts])
    return coeff

def move(mm,x):
    return mm*x

def design():
    coeff=originate()
    def h(vec,df):
        return np.array([[fn(*vec,*pair) for fn in row] for row,pair in zip(coeff,[(0.,0.),*df])])
    Z=np.zeros((2,2))
    z=np.zeros(6)
    C=np.array([h(v,Z) for v in np.eye(6)])-h(z,Z)
    M=C[:3,:,0].T
    b=h(z,Z)[:,0]
    e=np.array([.3125017303,.2449863701,.4425118996])
    for al in [1,2,3,3.5,4,5,6]:
        deriv=np.r_[al,np.linalg.solve(M[:2,1:],-b[:2]-M[:2,0]*al),np.zeros(3)]
        for f in [False,True]:
            df=Z.copy()
            if f:
                for i in range(2):
                    for j in range(2):
                        df[i,j]=1.
                        w=h(deriv,df)[i+1,1+j*2]
                        df[i,j]=-1.
                        v=h(deriv,df)[i+1,1+j*2]
                        df[i,j]=0.
                        u=h(deriv,df)[i+1,1+j*2]
                        df[i,j]=-(w-v)/(2*(w+v-2*u))
            T=h(deriv,df)
            g=T[:,1].copy()
            g[1:]-=T[1:,2]**2/T[1:,3]
            L=np.linalg.solve(M[:2,1:],(g@e-g)[:2])
            D=deriv.copy()
            D[4:]=L/2
            print('d',D,'correction',df if f else 'constant','margin',round(g@e,5),'yy',T[1:,3])
if __name__=='__main__':
    design()
