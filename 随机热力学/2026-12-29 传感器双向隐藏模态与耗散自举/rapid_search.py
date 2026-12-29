"""Optional high-precision search for the inserted visible pair. No file writes."""
from mpmath import mp

def search(d,g):
    d,g=mp.mpf(d),mp.mpf(g)
    s=mp.sqrt(1-d*d)
    y=mp.atanh(d/g)
    omega=mp.sqrt(g*g-d*d)
    h=g+1
    J=h*h/omega**2-1
    P=h/omega**2
    D=1/s**2+(mp.atanh(d)+y)/d-P

    def params(c,u):
        z=mp.sqrt(1-c*c)
        a=h/omega*mp.sinh(u)-u
        b=D-d*d/s**2-h/omega*(mp.cosh(y)-mp.cosh(u))
        C=D*s*s+2*J*omega*(mp.cosh(u)-mp.cosh(y))
        m=s/z
        return C+D*s*s+2*m*(c*mp.atanh(c)-a*c-b)

    def solve(u):
        p=omega*mp.cosh(u)
        b=omega*mp.sinh(u)
        L=P*p-1
        f=J/s
        t=(f*f-P*P)/(f*L+P*mp.sqrt(L*L+b*b*(f*f-P*P)))
        c=t*b/mp.sqrt(1+t*t*b*b)
        return params(c,u),c,u

    left,right=mp.mpf(0),y
    for k in range(150):
        u=(left*2+right)/3
        v=(left+2*right)/3
        if solve(u)[0]<solve(v)[0]:
            right=v
        else:
            left=u
    val,c,u=solve((left+right)/2)
    # Round just the lower coordinate and lower visible rate.
    # Both complementary values follow from exact rational products.
    return val,h-omega*mp.exp(u),s*mp.sqrt((1-c)/(1+c))


if __name__=="__main__":
    mp.dps=60
    for g in ("2.4","2.6","2.7","2.8","2.84","2.85","2.851","2.8519","2.85192"):
        val,L,t=search("0.6",g)
        print(g,mp.nstr(val,8),int(mp.nint(L*10**12)),int(mp.nint(t*10**12)))
