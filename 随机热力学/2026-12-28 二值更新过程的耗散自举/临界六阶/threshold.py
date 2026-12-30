"""Generate figure data using the critical curve parametrization and residuals."""
from decimal import Decimal as D, localcontext
from pathlib import Path
import sys
import json
from io import StringIO
import csv


ROOT = Path(__file__).resolve().parent


def rows():
    with localcontext() as ctx:
        ctx.prec = 56
        table = [(0, 0, 3, 4)]
        for i in range(1, 401):
            z = D(i)/25
            p = (z/2).exp()
            e = p*p
            N, M = 2*e-2-2*z-z*z, e-1/e-2*z
            k = (N/M).sqrt()
            a = (p-k)/(p+k)
            h = 2*a*(k*k+1)/(k*k-1)
            ratio = (k+1)*(p-1)/((k-1)*(p+1))
            b = 2*a/(h-2*a)
            v = ((1+a)/(1-a)).ln()+((1+2*b).ln()/2-b)
            assert abs(1-(v*(1-a*a)/(2*a))**2-b*b*(1+a)**2/a)<D("1e-44")
            assert all(u<v for u, v in zip(table[-1], (z, a, h, ratio)))
            table.append((+z, +a, +h, +ratio))
        table.append(("", 1, 6, 3+2*D(2).sqrt()))
    return table


def data():
    f = StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["curve_parameter", "a", "h_critical", "pole_ratio"])
    for z, a, h, r in rows():
        w.writerow([z]+[format(x, ".16f") for x in (a, h, r)])
    return f.getvalue()


def draw():
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    rows0 = [(float(a), float(h), float(r)) for z, a, h, r in rows()]
    ref = json.loads((ROOT/"onset.json").read_bytes())
    marks = [(r["a_times_80"]/80, r["h"][0]/10**15, r["M_over_L"][0]/10**15)
             for r in ref["curve"]]
    c = Canvas(str(ROOT/"threshold.pdf"), pagesize=(514, 214), invariant=1)
    c.setTitle("Attainment and the two visible poles")
    ink, teal, orange = "#152E44", "#086662", "#A94717"
    def label(x, y, text, size=9, color=ink, align="center", font="Helvetica"):
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        fn = {"center": c.drawCentredString, "left": c.drawString, "right": c.drawRightString}[align]
        fn(x, y, text)
    def line(pts, color=ink, width=0.7, shade=None):
        p = c.beginPath()
        p.moveTo(*pts[0])
        for x, y in pts[1:]:
            p.lineTo(x, y)
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        if shade:
            c.setFillColor(HexColor(shade))
            p.close()
        c.drawPath(p, stroke=int(not shade), fill=int(bool(shade)))
    def frame(x0, bottom, top, title, letter, ticks, col):
        x1 = x0+212
        def xy(a, y):
            return x0+212*a, 33+151*(y-bottom)/(top-bottom)
        def tag(a, y, t, shade, fs=9):
            label(*xy(a,y),t,fs,shade)
        label(x0-5, 196, letter, 12, ink, "right", "Helvetica-Bold")
        label(x0+3, 196, title, 11, ink, "left", "Helvetica-Bold")
        edge = [xy(r[0], r[col]) for r in rows0]
        line(edge+[xy(1,top),xy(0,top)], shade="#E1F2ED")
        line(edge+[xy(1,2 if col==1 else bottom),xy(0,bottom)], shade="#FDEEE1")
        if col==1:
            line([xy(0,0),xy(1,2),xy(1,0)], shade="#ECEFF1")
        for a in (0, .2, .4, .6, .8, 1):
            x = xy(a, bottom)[0]
            line([(x,33),(x,184)],"#BACACE",.36)
            label(x, 19, "%g"%a)
        for t in ticks:
            y = xy(0,t)[1]
            line([(x0,y),(x1,y)],"#BACACE",.36)
            label(x0-6, y-3, "%g"%t, align="right")
        line([(x0,184),(x0,33),(x1,33)])
        label((x1+x0)/2, 4, "Drive  a", 10)
        line(edge, teal, 1.8)
        for row in marks[1::2]:
            x, y = xy(row[0], row[col])
            c.setFillColor(HexColor("#FFFFFF"))
            c.setStrokeColor(HexColor(teal))
            c.setLineWidth(1.1)
            c.circle(x,y,2.0,stroke=1,fill=1)
        if col==1:
            line([xy(0,0),xy(1,2)],"#7C858B")
            tag(.23,5.32,"Two phases suffice",teal,9.5)
            tag(.55,2.36,"No finite minimizer",orange,9.5)
            tag(.76,.55,"Outside the model","#52626C",8.4)
        else:
            c.setDash([3,2])
            line([xy(0,3),xy(1,3)],"#89513A",.8)
            c.setDash([])
            tag(.25,5.55,"Two phases suffice",teal,9.5)
            tag(.58,3.82,"No finite minimizer",orange,9.5)
            tag(.5,2.64,"Earlier sufficient range", "#80513A",8.5)
    frame(28,0,6.4,"Rate parameter  h","a",[0,1,2,3,4,5,6],1)
    frame(287,2.25,6.25,"Pole ratio  M / L","b",[2.5,3,3.5,4,4.5,5,5.5,6],2)
    c.showPage()
    c.save()


if __name__=="__main__":
    if not __debug__ or set(sys.argv[1:])-{"--write","--draw"}:
        raise RuntimeError("usage: python -B threshold.py [--write] [--draw]")
    table = data()
    path = ROOT/"threshold.csv"
    if "--write" in sys.argv:
        path.write_text(table, encoding="utf8", newline="\n")
    assert path.read_text(encoding="utf8")==table
    if "--draw" in sys.argv:
        draw()
    print("Figure data verified, 400 interior points plus both limits.")
