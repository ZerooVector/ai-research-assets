"""Optional floating search. Does not update the exact certificate inputs."""
import numpy as np
from scipy.optimize import minimize
from two_moments import cases


def search(d,g):
    s=np.sqrt(1-d*d)
    y=np.arctanh(d/g)
    omega=np.sqrt(g*g-d*d)
    W=omega**2
    h=g+1
    J=h*h/omega**2-1
    D=1/s**2+(np.arctanh(d)+y)/d-h/W

    def params(x):
        c,v=x
        z=np.sqrt(1-c*c)
        a=h/omega*np.sinh(v)-v
        b=D-d*d/s**2-h/omega*(np.cosh(y)-np.cosh(v))
        C=D*s*s+2*J*omega*(np.cosh(v)-np.cosh(y))
        m=max(0.,-(c*np.arctanh(c)-c*a-b)/(D*z*z))
        return C-D*m*m*z*z, m, c, v

    res=minimize(lambda x:params(x)[0], x0=[d*.8,y*.6],
                 method="Nelder-Mead",bounds=[(.001,.9999),(.001,y)],tol=1e-12)
    phi, m, c, v = params(res.x)
    return res.status, phi, (h-omega*np.exp(v),h-omega*np.exp(-v),m,c)


if __name__=="__main__":
    for gs,*raw in cases:
        status,value,p=search(.6,float(gs))
        print(gs,status,value,p,"distance to stored input",max(abs(x-y/1e8) for x,y in zip(p,raw)))
