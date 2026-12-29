"""Suggest dual fields for the 2-D closed class with adaptive exterior continuation."""
from closed_probe import get, primitives, residual, ROOT, np, json
from mesh_search import s2


def current(x, W, Z, delta, g, nu):
    h = 1+g
    y = s2/x
    phix = (x-h)**2-g*g+.36
    phiy = (y-h)**2-g*g+.36
    A = (W*phix-nu)/x+delta
    B = (Z*phiy-nu)/y-delta
    m = (B-A)/2
    u = np.arcsinh(m)/2
    for _ in range(9):
        u -= (2*u+np.sinh(2*u)-m)/(2+2*np.cosh(2*u))
    t = np.tanh(u)
    return (A+B)/2-2*np.sinh(u)**2, t, -2*t*x/((1+t)*phix), 2*t*y/((1-t)*phiy)


def continuation(rec, nu, steps=600):
    g = rec["g"]
    h = 1+g
    u, k, x, w, t = get(rec)
    R = h+np.sqrt(g*g-.36)
    def update(w,l,a,b,k):
        return w+1/(k-b)-1/(k-a), l+np.log((k-a)/(k-b))-(w-1/(k-a))*(b-a)
    v = x[-1]
    q = s2/v
    W,L = primitives(u,k)(np.asarray([v,q]))
    wh, wl = W
    lh, ll = L
    ext = []
    first = current(v,wh,wl,lh-ll,g,nu)[0]
    best = first
    for i in range(steps+2):
        a,b,c,d = current(v,wh,wl,lh-ll,g,nu)
        c = max(c, 1.e-5)
        d = max(d, 1.e-5)
        kk = v+1/c
        kl = q+1/d
        delta = min((R-x[-1])/steps,.03/c)
        if i>0 and a-first<-.05:
            break
        if a-first>.001 or R-v<delta*1.1:
            break
        t0 = v+delta
        q0 = s2/t0
        wh,lh = update(wh,lh,v,t0,kk)
        wl,ll = update(wl,ll,q,q0,kl)
        ext.append((t0,kk,kl))
        best = min(best,a)
        v,q = t0,q0
    return ext,best-first


def candidate(rec, steps):
    mu,nu = residual(rec)
    u,k,x,w,t = get(rec)
    ext,diff = continuation(rec,nu,steps)
    if ext:
        z,a,b = np.array(ext).T
        nu += (2+2*rec['g'])*sum(1/(b-v)-1/(b-s2/u0) for v,u0,b in zip(
            np.r_[u[0],s2/z[:-1]], z, b))
        u = np.r_[s2/z[::-1],u,z]
        k = np.r_[b[::-1],k,a]
    val = primitives(u,k)
    g=rec["g"]
    R = 1+g+np.sqrt(g*g-.36)
    p = np.r_[np.linspace(.8,R,50000),x,u[len(u)//2:]]
    W,L = val(p)
    Z,M = val(s2/p)
    lower = current(p,W,Z,L-M,g,nu)[0]+nu
    print("extended",len(ext),diff,'loss',rec['claim']-np.min(lower),'location',p[np.argmin(lower)],
          'outside',u[-1], lower[49999],flush=True)
    return dict(g=g,n=rec["n"],knots=u[len(u)//2:].tolist(),K=k.tolist(),nu=float(nu),
                claim=rec["claim"],grid_min=float(np.min(lower)),steps=steps)


if __name__ == "__main__":
    out=[]
    for rec in json.loads((ROOT/"deep.json").read_bytes())["cases"]:
        if rec["n"]==128 or rec["g"]==2.2 and rec['n']==64:
            out.append(candidate(rec,400))
    (ROOT/'closed_fields.json').write_text(json.dumps(out,indent=2)+"\n", encoding='utf8',newline='\n')
