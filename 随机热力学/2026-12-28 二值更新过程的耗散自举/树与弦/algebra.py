"""Exact symbolic checks for a single contrast on a balanced or active path."""
from pathlib import Path
from sympy import Matrix, symbols, cancel, expand, factor, zeros, simplify
import json
import sys

checks = []
root = Path(__file__).resolve().parent


def same(name, expr):
    for scalar in list(expr) if isinstance(expr, Matrix) else [expr]:
        assert cancel(scalar) == 0, (name, factor(scalar))
    checks.append(name)


def tangent(c, b, X, Y, dc, db, dx, dy, logs, ratios):
    return sum((dc[i]*Y[i]+c[i]*dy[i]-db[i]*X[i]-b[i]*dx[i])*logs[i]
               +(c[i]*ratios[i]-b[i])*(dy[i]/ratios[i]-dx[i])
               for i in range(len(X)))


def split(c, b, X, Y, V, E, p):
    return E*c, -b*E-b*V*V.T, E*X-p*V, -Y*E-Y*V*V.T


def H(c, b, X, point):
    dc, db, dx, dy = point
    return ((dc*X+c*dy-db*X-b*dx)*(dy-dx)/X
            -(c-b)*(dy**2-dx**2)/(2*X))


def joint():
    A, C, z, t, l, m, a, f, p, xj, xk, xl = symbols(
        "A C z t logz logt alpha beta p Xj Xk Xl")
    X = Matrix([xj, xk])
    Y = Matrix([[xj*z, xk*t]])
    c = C*X
    b = A*Y
    V = Matrix([a/xj, f/xk])
    U, Z = a+f, a*z+f*t
    x = U+p
    E = zeros(2)
    E[0, 1] = -V[0]*V[1]
    changes = split(c, b, X, Y, V, E, p)
    direct = sum(V[i]**2*(c[i]*Y[i]-b[i]*X[i]) for i in range(2))
    cut = tangent(c, b, X, Y, *changes, [l, m], [z, t])
    center = H(A*xl, C*xl, xl, [(V.T*c)[0], (b*V)[0], x, Z])
    J0 = C*Z*(a*l+f*m)-A*x*(a*z*l+f*t*m)-(A-C)*Z*(U-x)
    gap = (C*z-A*t)*(l-m)+(A-C)*(z-t)
    same("center", center-C*(U-x)*(Z-x)+(A-C)*(Z**2-x**2)/2)
    same("orientation jk", cut+direct+J0+a*f*gap)
    rev = tangent(c, b, X, Y, *split(c, b, X, Y, V, E.T, p), [l, m], [z, t])
    same("orientation kj", rev+direct+J0+a*f*((C*t-A*z)*(m-l)+(A-C)*(t-z)))
    total = cancel(center+cut+direct)
    fz, ft = 1-z+z*l, 1-t+t*m
    q = A*(a*fz+f*ft)
    same("coefficient linear in p", total.diff(p).subs(p, 0)-q)
    same("curvature in p", total.diff(p, p)-A-C)
    minimum = total.subs(p, -q/(A+C))
    g = 1-(C/A)**2
    Dz, Dt = 1-z*z+2*z*l-fz**2/g, 1-t*t+2*t*m-ft**2/g
    cross = 1-z*t+(z+t)*l+t-z-fz*ft/g
    same("joint quadratic", 2*minimum/(A-C)-a*a*Dz-f*f*Dt-2*a*f*cross)
    return str(factor(gap))


def balanced():
    xi, xj, xl, ci, cj, bi, bj, cl, bl, z, l, u = symbols(
        "Xi Xj Xl ci cj bi bj cl bl z logz u")
    X = Matrix([xi, xj])
    Y = Matrix([[xi, z*xj]])
    c = Matrix([ci, cj])
    b = Matrix([[bi, bj]])
    V = Matrix([1, u])
    E = zeros(2)
    E[0, 1] = -u
    changes = split(c, b, X, Y, V, E, -u*xj)
    for name, obj, expected in zip(["dc", "db", "dX", "dY"], changes,
                                   [-cj, -bj, 0, -z*xj]):
        same(name+" mixed first coordinate", obj[0].diff(u).subs(u, 0)-expected)
        same(name+" mixed second coordinate", obj[1].diff(u).subs(u, 0))
    direct = sum(V[i]**2*(c[i]*Y[i]-b[i]*X[i]) for i in range(2))
    cut = tangent(c, b, X, Y, *changes, [0, l], [1, z])
    center = H(cl, bl, xl, [(V.T*c)[0], (b*V)[0], xi, xi+u*z*xj])
    same("old mixed term", cut.diff(u).subs(u, 0)+(ci-bi)*z*xj)
    same("new mixed term", center.diff(u).subs(u, 0)-(ci-bi)*z*xj)
    total = expand(cut+direct+center)
    same("constant term", total.subs(u, 0))
    same("linear term", total.diff(u).subs(u, 0))
    same("missing exit mixed term", total.subs(xi, 0).diff(u).subs(u, 0))
    for v in range(2):
        Q = zeros(2)
        Q[v, 1-v] = 1
        der = tangent(c, b, X, Y, Q*c, -b*Q, Q*X, -Y*Q, [0, l], [1, z])
        i, j = v, 1-v
        der += -b[i]*X[j]+Y[i]*c[j]+c[i]*Y[j]-X[i]*b[j]
        r, rj = [1, z][i], [1, z][j]
        prop = ((r*c[i]*X[j]-b[j]*X[i]*r/rj)*(rj/r-1)
                -(c[j]*Y[i]-b[i]*X[j])*[l, -l][i])
        same("formal D"+str(v), der-prop)
        if v == 0:
            same("opening at zero cut", der.subs(xi, 0)-xj*(ci*(z-1)+bi*l))
    return str(factor(total.coeff(u, 2)))


def cut_limit():
    x, y, h, k, c, b, dc, db, l, a = symbols("x y h k c b dc db L a")
    diff = ((c+a*dc)*(y+a*k)-(b+a*db)*(x+a*h))*(l+a*(k/y-h/x))
    dy = tangent([c], [b], [0], [0], [0], [0], [h], [k], [l], [y/x])
    same("zero cut coefficient", diff.diff(a).subs(a, 0)-dy-(dc*y-db*x)*l)
    m, n, r, v = symbols("m n r v")
    exact = ((c+a*m)*(x+a*r)-(b+a*n)*(x+a*v))*(
        a*(r-v)/x-a**2*(r**2-v**2)/(2*x**2))
    same("center Hessian", expand(exact).coeff(a, 2)-H(c, b, x, [m, n, v, r]))


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B algebra.py [--write]")
    cut_limit()
    result = dict(gap=joint(), balanced_u2=balanced(), checks=checks)
    path = root/"algebra.json"
    if sys.argv[1:]:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")
    assert result == json.loads(path.read_bytes())
    print(len(checks), "symbolic groups verified")


if __name__ == "__main__":
    main()
