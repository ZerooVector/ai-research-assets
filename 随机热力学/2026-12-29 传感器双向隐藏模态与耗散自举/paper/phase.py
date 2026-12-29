"""Data for the figures. Verification uses only the standard library.

Run with --draw to regenerate the three vector plots using ReportLab 4.4.10.
The plot samples are not used in the interval proofs.
"""
from decimal import Decimal as D, getcontext, ROUND_CEILING
from pathlib import Path
import csv
import io
import json
import sys
from math import log10

HERE=Path(__file__).resolve().parent
source=HERE.parent/"window"
getcontext().prec=52
one=D(1)


def at(x):
    return ((1+x)/(1-x)).ln()/2


def bisect(f,l,r):
    L,R=f(l),f(r)
    assert L*R<0
    for _ in range(120):
        m=(l+r)/2
        if f(m)*L<0:
            r=m
        else:
            l=m
    return (l+r)/2


def roots(d):
    z=d*d
    r=1-z
    t=at(d)
    def test(g,i):
        h=1+g
        W=g*g-z
        X=(t+at(d/g))/d
        J=(2*h-r)/W
        m=r*(X-g/W)
        H=1+r*(X-h/W)
        return [m*m+4*z*h*(g+z)/W**2-1,
                1-r*(X-(g+z)/W)-z*J*J,H*(2-H-r**2/W)-2*z*J*J][i]
    vals=[bisect(lambda u:test(u,i),D(2),D(4)) for i in range(3)]
    assert 2<vals[0]<vals[1]<vals[2]<4
    return vals


def family():
    d=D(".6")
    z=d*d
    r=1-z
    G=roots(d)[0]
    W=G*G-z
    m=r*((at(d)+at(d/G))/d-G/W)
    v=2*(G+z)/(W*(1+m))
    Z=G*G+2*G+z+2*G*r*v-z*r*v*v
    q0=(G*G+z+2*G*z+z*r*v*(v+2))/Z
    n0=(W-2*z*v*(1+G)-z*r*v*v)/(Z*W)
    def calc(g):
        x=g-G
        q,n=q0+D(".52")*x,n0-D(".052")*x
        W=g*g-z
        h=g+1
        P=(g+q)/W
        J=h*P-1+n*r
        T=1+r*((at(d)+at(d/g))/d-P-n)
        Y=z*J+r*(g*P-1+n*(g-z))
        R=q+n*(g*g+z+2*g*z)-Y**2/(2-T)
        a=1+z*J*J/(T*R)
        return a,int((a/2).to_integral_value(rounding=ROUND_CEILING))*2
    doc=json.loads((source/"threshold.json").read_bytes())
    for row in doc["law"]["table"]:
        val,k=calc(D(row["g"][0]))
        l,r0=map(D,row["threshold"])
        assert k==row["first_even"] and l<=val<=r0
    return G,calc


def values():
    f=io.StringIO()
    c=csv.writer(f,lineterminator="\n")
    c.writerow(["d","g_s","g_r","g_2"])
    nums=[D(".0001")]+[D(j)/200 for j in range(1,200)]+[D(".999"),D(".9999"),D(".99999")]
    for d in nums:
        g,gr,g2=roots(d)
        c.writerow([str(d)]+[format(v,".16f") for v in (g,gr,g2)])
    g0,calc=family()
    out=io.StringIO()
    writer=csv.writer(out,lineterminator="\n")
    writer.writerow(["g_minus_gs","continuous_order","least_even_order"])
    offsets=[D(10)**(-5+D(i)/160) for i in range(747)]
    for j in range(2,104,2):
        root=bisect(lambda g:calc(g)[0]-j,g0+D("1e-6"),D("2.86"))
        offsets.extend([root-g0-D("1e-14"),root-g0+D("1e-14")])
    offsets=sorted(offsets+[D("2.86")-g0])
    for dx in offsets:
        p,k=calc(dx+g0)
        writer.writerow([format(dx,".19f"),format(p,".16f"),str(k)])
    return {"phase.csv":f.getvalue(),"orders.csv":out.getvalue()}


def rows(name):
    with (HERE/name).open(encoding="utf8") as h:
        return list(csv.DictReader(h))


ink="#192d3d"
teal="#04776b"
ochre="#ad4b18"
blue="#244f9b"
gray="#566475"
light="#dce4e7"


def draw():
    from reportlab.pdfgen.canvas import Canvas
    from reportlab.lib.colors import HexColor
    def start(name,w,h,title):
        nonlocal c
        c=Canvas(str(HERE/name),pagesize=(w,h),invariant=1)
        c.setAuthor("AI research assets")
        c.setTitle(title)
        c.setLineCap(1)
        c.setLineJoin(1)
    def stroke(pts,color=ink,width=1,dash=()):
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setDash(list(dash))
        path=c.beginPath()
        path.moveTo(*pts[0])
        for x,y in pts[1:]:
            path.lineTo(x,y)
        c.drawPath(path)
        c.setDash([])
    def text(x,y,label,align=0,color=ink,f="Helvetica",size=8):
        c.setFillColor(HexColor(color))
        c.setFont(f,size)
        [c.drawString,c.drawCentredString,c.drawRightString][align](x,y,label)
    def dot(x,y,color=ink,r=1.85,shape=0):
        c.setFillColor(HexColor(color))
        if shape==1:c.rect(x-r,y-r,2*r,2*r,fill=1,stroke=0)
        else:c.circle(x,y,r,fill=1,stroke=0)
    def rect(x,y,w,h,color):
        c.setFillColor(HexColor(color))
        c.rect(x,y,w,h,fill=1,stroke=0)
    def polygon(pts,color):
        p=c.beginPath()
        p.moveTo(*pts[0])
        for a,b in pts[1:]:p.lineTo(a,b)
        p.close()
        c.setFillColor(HexColor(color))
        c.drawPath(p,fill=1,stroke=0)
    def axis(xlo,ylo,xhi,yhi,xs,ys,xlabel,ylabel,dy=0):
        for x,t in xs:
            stroke([(x,ylo),(x,ylo-2.8)],gray,.55)
            text(x,ylo-11,t,1,gray,size=7.5)
        for y,t in ys:
            stroke([(xlo-2.5,y),(xhi,y)],light,.5)
            text(xlo-5,y-2.6,t,2,gray,size=7.5)
        stroke([(xlo,yhi),(xlo,ylo),(xhi,ylo)],ink,.7)
        text((xlo+xhi)/2,ylo-24,xlabel,1,size=8.4)
        c.saveState()
        c.translate(9+dy,(yhi+ylo)/2)
        c.rotate(90)
        text(0,0,ylabel,1,size=8.4)
        c.restoreState()
    c=None
    start("phase.pdf",245,176,"Three thresholds for a binary sensor")
    f=rows("phase.csv")
    x=lambda d:34+202*d
    y=lambda g:30+137*(g-1.9)/2.05
    paths=[[(x(float(j["d"])),y(float(j[k]))) for j in f] for k in ("g_s","g_r","g_2")]
    polygon(paths[0]+[(x(1),y(1.9)),(x(0),y(1.9))],"#f7e9df")
    polygon(paths[0]+paths[2][::-1],"#f0f6f6")
    axis(x(0),y(1.9),x(1),y(3.95),[(x(j/5),str(j/5)) for j in range(6)],
         [(y(j/2),str(j/2)) for j in range(4,8)],"Signal amplitude  d","Kinetic parameter  g")
    stroke([(x(.6),y(1.9)),(x(.6),y(3.37))],gray,.6,(1.5,2))
    for j,col,dash in [(2,blue,(4,2)),(1,teal,(1.0,1.7)),(0,ochre,())]:
        stroke(paths[j],col,1.5,dash)
        dot(*paths[j][120],col)
    text(x(.045),y(3.52),"Two waiting statistics",0,blue,"Helvetica-Bold",8)
    stroke([(x(.28),y(3.48)),(x(.35),y(2.88))],blue,.55)
    text(x(.04),y(2.405),"With rapid flips",0,teal,"Helvetica-Bold",8)
    text(x(.646),y(2.28),"Full record",0,ochre,"Helvetica-Bold",8)
    stroke([(x(.835),y(2.41)),(x(.824),y(2.65))],ochre,.55)
    text(x(.59),y(3.455),"d = 0.6",1,gray,"Helvetica",7.3)
    c.save()

    start("orders.pdf",245,182,"Required order and distance above threshold")
    x=lambda a:42+193*(log10(a)+5)/4.72
    y=lambda b:30+141*log10(b)/4.7
    axis(42,30,235,171,[(x(10**(-j)),("0."+"0"*(j-1)+"1")) for j in range(5,0,-1)],
         [(y(10**j),format(10**j,",")) for j in range(5)],
         "Distance above the threshold","Order of the rapid-flip density")
    v=rows("orders.csv")
    line=[(x(float(t["g_minus_gs"])),y(int(t["least_even_order"]))) for t in v]
    curve=[(x(float(t["g_minus_gs"])),y(float(t["continuous_order"]))) for t in v]
    stroke(line,blue,1.55)
    stroke(curve,ochre,.85,(2,2))
    j=rows("phase.csv")[120]
    dx=2.4-float(j["g_s"])
    dot(x(dx),y(26),teal,2.2)
    stroke([(x(dx),y(26)+3),(x(dx)+6,y(26)+20)],teal,.6)
    text(x(dx)+5,y(26)+24,"26 at g = 2.4",1,teal,"Helvetica-Bold",8)
    for i,(lab,col,dash) in enumerate([("Least even order",blue,()),("Continuous cutoff",ochre,(2,2))]):
        h0=48+i*12
        stroke([(51,h0),(66,h0)],col,1.3,dash)
        text(70,h0-2.7,lab,0,col,size=7.8)
    c.save()

    start("window.pdf",245,178,"Finite windows at d = 0.6 and g = 2.4")
    x=lambda k:36+199*(log10(k)/log10(2)-1)/9
    y=lambda v:30+135*v/1.2
    axis(36,30,235,165,[(x(2**j),str(2**j)) for j in [1,2,3,4,5,6,7,8,9,10]],
         [(y(j/5),str(j/5)) for j in range(7)],
         "Number of flips  k","Lower bound on dissipation")
    stroke([(36,y(1.1382719909)),(235,y(1.1382719909))],gray,.8,(3,2))
    text(91,y(1.1382719909)-8.5,"Full-record minimum",1,gray,size=7.5)
    record=[u for u in rows("../window/window.csv") if u["tau"]=="1/100"]
    for idx,(field,color,label) in enumerate([("shared_lo",teal,"Path bound"),("uniform_lo",ochre,"Uniform weight")]):
        pts=[(x(int(r["k"])),y(float(r[field]))) for r in record]
        stroke(pts,color,1.2,() if not idx else (4,2))
        for X,Y in pts:dot(X,Y,color,1.75,idx)
        ty=80-idx*14
        stroke([(113,ty),(131,ty)],color,1.2,() if not idx else (4,2))
        dot(122,ty,color,1.75,idx)
        text(136,ty-2.7,label,0,color,"Helvetica-Bold",8)
    c.save()


if __name__=="__main__":
    if not __debug__ or set(sys.argv[1:])-{"--draw","--write"}:
        raise ValueError("run without -O, optional --write and --draw")
    for k,v in values().items():
        p=HERE/k
        if "--write" in sys.argv:
            p.write_text(v,encoding="utf8",newline="\n")
        assert p.read_text(encoding="utf8")==v
        print(k,len(v.splitlines())-1,"samples")
    if "--draw" in sys.argv:
        draw()
