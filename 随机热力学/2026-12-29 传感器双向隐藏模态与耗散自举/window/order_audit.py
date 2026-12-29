"""Cross-check the finite-order reduction using the drift before symmetrization.

Decimal tests are diagnostics. The sign proof is the integer enclosure in thresholds.py.
"""
from decimal import Decimal as D, getcontext
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import json
import sys
import thresholds as it

if not __debug__:
    raise ValueError("do not use -O")
getcontext().prec = 90
here = Path(__file__).resolve().parent
d = D("0.6")
z, r = d*d, 1-d*d
a, b = 1-d, 1+d
zero, one = D(0), D(1)
I = it.I


def at(x):
    return ((1+x)/(1-x)).ln()/2


def iv(x):
    return I(F(x))


def hit(x, box):
    # Account for cancellation in the Decimal oracle at exact zeros.
    pad = D("1e-70")
    assert D(box.lo)/I.unit-pad <= x <= D(box.hi)/I.unit+pad, (x, it.view(box,21))


def member(x, ends):
    assert D(ends[0]) <= x <= D(ends[1]), (x, ends)


def critical():
    l, u = D("2.38"), D("2.39")
    for _ in range(273):
        g = (l+u)/2
        W = g*g-z
        m = r*((at(d)+at(d/g))/d-g/W)
        if m*m+4*z*(g+1)*(g+z)/W**2 > 1:
            l = g
        else:
            u = g
    w = 2*(g+z)/(W*(1+m))
    Z = g*g+2*g*w*r+2*g+z-w*w*z*r
    return g, (g*g+z+2*g*z+z*r*w*(w+2))/Z, (W-2*z*w*(g+1)-z*r*w*w)/(W*Z)


gs, q0, n0 = critical()
hit(gs, it.ct.G)
hit(q0, it.ct.q0)
hit(n0, it.ct.n0)


class Direct:
    def __init__(self,g,fixed=False):
        self.g = g
        q,n = (D(".65"),D(".05568")) if fixed else (
            q0+D(".52")*(g-gs),n0-D(".052")*(g-gs))
        self.src = it.data(F(g),F(q),F(n)) if fixed else it.ct.Data(iv(g))
        h, W = g+1, g*g-z
        self.h, self.W = h, W
        self.q, self.n = q,n
        P = (g+q)/W
        X = (at(d)+at(d/g))/d
        self.P, self.X = P,X
        J = self.J = h*P-1+n*r
        Y = self.Y = z*J+r*(g*P-1+n*(g-z))
        base = self.base = 1+r*(X-P-n)
        self.beta = n*W
        self.lam = q-1
        self.A = z*J**2/base
        k0 = g*g+z+2*g*z
        self.rp = q+n*k0-Y**2/(2-base)
        self.rm = q-n*k0-self.A
        for x, box in ((q,self.src.q),(n,self.src.n),(J,self.src.T),
                       (base,self.src.D),(Y,self.src.Y),(self.rp,it.residual(self.src))):
            hit(x,box)
        self.offset = 2*base+J*(1-g)+q-1
        self.alpha = -1-X
        self.nu = h*P-X

    def row(self,j,u,eps):
        g, h, W = self.g, self.h, self.W
        x = [b+(g-d)*u, b-2*d*u, a-(g+d)*u][j]
        def raw(v):
            mid = min(b,max(v,a))
            t = h-mid
            w = (v-mid)/t
            A = (1+w)/t
            Z = -(t/W.sqrt()).ln()+w-w*w/2
            out = self.nu+(v-2*h-self.lam)*A+Z
            ent = self.alpha+self.P*v-Z
            C = ((2*h-r+self.beta*r+self.lam*v)*A-self.J*v+self.offset)/2
            H = C-self.base
            cap = self.base*((1+(1+eps)*H/self.base).ln()/(1+eps)).exp()
            adj = C-eps*H*H/(2*(self.base+(1+eps)*min(H,zero)))
            assert 0 < adj <= cap+D("1e-80") and cap <= C+D("1e-80")
            return v,out,ent,C,adj,h-W*A
        fwd = raw(x)
        rev = raw(fwd[-1])
        assert max(abs(fwd[3]-rev[3]),abs(rev[-1]-x)) < D("1e-80")
        orig = it.endpoint(self.src,j,iv(u))
        hit(fwd[3], self.src.D+orig[0])
        return fwd,rev,orig

    def coeff(self,i,j):
        p,_,left = i
        _,q,right = j
        def pair(p,q):
            return p[1]+q[2]+self.n*(p[-1]*q[0]+r)
        F,G = pair(p,q),pair(q,p)
        # (1+c)/4 and (1-c)/4 multiplied by p_w.
        M = (p[4]*q[4]).sqrt()
        A = (b*F+a*G)/4+d*at(d)+M
        B = (b*F-a*G)/2+2*at(d)+2*d
        C = A-2*M+4
        return A,B,C

    def local(self,eps):
        tests = 0
        for xs,ys,scale in product([-1,1],["-1","-.5","-.09","0",".25",".97","1"],
                                   [".024",".002","1e-5"]):
            x,y,o = D(xs),D(ys),D(scale)
            def entry(u):
                if u >= 0:
                    return self.row(0,u*o,eps)
                return self.row(1,-u*o*(self.g-d)/(2*d),eps)
            A,B,C = self.coeff(entry(x),entry(y))
            mp,mm = (x+y)/2,(x-y)/2
            w = o*self.Y*mp/(2*(2-self.base))
            leading = ((self.rp-eps*self.A)*mp**2+(self.rm-eps*self.A)*mm**2)/2
            e,j = 8*d/3,D("1.1")
            poly = A+w*(B+w*(C+w*(e+j*w)))
            t3 = (poly-leading*o**2)/o**3
            t2 = (B+w*(2*C+w*(3*e+4*j*w)))/o**2
            l = -one/3
            curv = C+e*(l+2*w)+j*((l+w)**2+2*w*w)
            margin = t3-o*t2**2/(4*curv)
            checked = it.weighted_near(self.src,iv(o),(xs,iv(y)),iv(eps))
            assert checked
            hit(margin,checked[0])
            hit(curv,checked[1])
            tests += 1
        return tests

    def edges(self,eps):
        rows = [self.row(j,D(u),eps) for j in range(3) for u in
                ["0",".013",".08",".45","1"]+([] if j==1 else ["1.3","2.75","4.3"])]
        tested = 0
        for v,w in product(rows,repeat=2):
            A,B,C = self.coeff(v,w)
            p,q = v[-1],w[-1]
            def sqr(t):
                H = t[0]
                bot = self.src.D+(1+iv(eps))*I.make(min(H.lo,0),min(H.hi,0))
                return (self.src.D+H-iv(eps)*H**2/(2*bot)).sqrt()
            loss = p[-1]*q[-1]-sqr(p)*sqr(q)
            l,m,n,_ = it.coefficients(self.src,p,q)
            hit(A,l-loss)
            hit(B,m)
            hit(C,n+loss)
            for x in (-one/3,-one/9,zero,one/7,D(".65"),D(".99"),one):
                val = A+x*(B+x*(C+x*(8*d/3+D("1.1")*x)))
                if x < 1:
                    pw = 1+x*x+2*d*x
                    c = (d*(1+x*x)+2*x)/pw
                    F,G = v[0],w[1]
                    direct = (pw*c*at(c)+(1-x*x)*(F[4]*G[4]).sqrt()
                              +pw*(1+c)*(F[1]+G[2]+self.n*(F[-1]*G[0]+r))/4
                              +pw*(1-c)*(G[1]+F[2]+self.n*(G[-1]*F[0]+r))/4)
                    assert direct >= val-D("1e-77")
                assert val >= -D("1e-77")
                tested += 1
        return tested


def main():
    src = json.loads((here/"threshold.json").read_bytes())
    for rec in src["law"]["table"]:
        g = D(rec["g"][0])
        c = Direct(g)
        threshold = 1+c.A/c.rp
        member(threshold,rec["threshold"])
        assert rec["first_even"]-2 < threshold <= rec["first_even"]
    out = []
    for g,fix in [(gs,False),(D("2.4"),True)]+[
            (D(x),False) for x in ("2.384988","2.4","2.46","2.61","2.74","2.86")]:
        c = Direct(g,fix)
        if fix:
            assert 22 < 1+c.A/c.rp < 24
        top = one/23 if fix else min(one,max(zero,c.rp/c.A))
        if g==gs:
            assert max(abs(c.rp),abs(c.rm)) < D("1e-74")
            top=zero
        for eps in sorted(set((zero,top/2,top))):
            out.append(dict(g=format(g,".18f"),fixed=fix,epsilon=format(eps,".18f"),
                            edges=c.edges(eps),local=c.local(eps)))
    report = dict(precision=getcontext().prec,thresholds=len(src["law"]["table"]),
                  edges=sum(t["edges"] for t in out),local=sum(t["local"] for t in out),
                  cases=out)
    content = json.dumps(report,indent=2)+"\n"
    dest = here/"order_audit.json"
    if sys.argv[1:]==["--write"]:
        dest.write_text(content,encoding="utf8",newline="\n")
    assert dest.read_text(encoding="utf8")==content
    print(report["edges"],"raw edge checks,",report["local"],"local expansions")


if __name__=="__main__":
    if sys.argv[1:] not in ([],["--write"]):
        raise ValueError("optional --write only")
    main()
