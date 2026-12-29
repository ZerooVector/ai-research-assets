"""Vector figure using the stored state-count and path certificates.
ReportLab 4.4.10. Run only to rebuild the figure, not to check the numbers.
"""
from pathlib import Path
import json
from fractions import Fraction as F
from math import hypot
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor


ROOT=Path(__file__).resolve().parent
def data(key):
    return json.loads((ROOT/(key+".json")).read_bytes())


C=canvas.Canvas(str(ROOT/"splitting.pdf"),pagesize=(510,156),invariant=1)
C.setAuthor("")
C.setTitle("A balanced split and a certified comparison")
ink="#182F49"
sea="#006D69"
rose="#A43D25"
grey="#505E69"
light="#CFD8DE"


def line(x,y,X,Y,color,width=1):
    C.setStrokeColor(HexColor(color))
    C.setLineWidth(width)
    C.line(x,y,X,Y)


def txt(x,y,string,size=8,color=ink,align="left",bold=False):
    C.setFillColor(HexColor(color))
    C.setFont("Helvetica-Bold" if bold else "Helvetica",size)
    dict(left=C.drawString,right=C.drawRightString,center=C.drawCentredString)[align](x,y,string)


def arrow(x,y,X,Y,color,thick=1.65):
    l=hypot(X-x,Y-y)
    a,b=(X-x)/l,(Y-y)/l
    line(x,y,X,Y,color,thick)
    X,Y=(x+X)/2+3*a,(y+Y)/2+3*b
    C.setFillColor(HexColor(color))
    p=C.beginPath()
    p.moveTo(X,Y)
    p.lineTo(X-6*a-2.6*b,Y-6*b+2.6*a)
    p.lineTo(X-6*a+2.6*b,Y-6*b-2.6*a)
    p.close()
    C.drawPath(p,stroke=0,fill=1)


def node(x,y,s,col=ink):
    C.setFillColor(HexColor(col))
    C.circle(x,y,9.4,fill=1,stroke=0)
    txt(x,y-2.9,s,8.6,"#FFFFFF","center",True)


txt(3,143,"(a)   A tie becomes informative",9.5,ink,bold=True)
txt(222,143,"(b)   Certified excess error at half a jump",9.5,ink,bold=True)
line(210,7,210,149,light,.65)
p=[(39,113),(9.7,57),(68.3,57)]
for i in range(3):
    line(*p[i],*p[(i+1)%3],grey,1.4)
for i,v in enumerate(["h","u","w"]):
    node(*p[i],v)
txt(39,32,"Original state",8,grey,"center")
txt(39,15,"h  to  u  to  h",8,ink,"center",True)
line(81,84,99,84,grey,1)
line(95,87,99,84,grey)
line(95,81,99,84,grey)
q=[(150,119),(110,84),(150,49),(190,84)]
for i in range(4):
    arrow(*q[i],*q[(i+1)%4],sea if i<2 else rose)
line(*q[1],*q[3],grey,1)
for i,v in enumerate(["h+","u","h-","w"]):
    node(*q[i],v,sea if i%2==0 else ink)
txt(150,29,"Two labelled copies",8,grey,"center")
txt(150,15,"h+  to  u  to  h-",8,sea,"center",True)

# Probability intervals. A universal lower and a single physical upper
# are combined with opposite endpoints of the unrestricted benchmark.
base=next(c for c in data("lower") if c["x"]=="1/2")
pstar=list(map(F,base["interval_probability"]))
four=data("four")["rows"][0]
p3=list(map(F,four["homogeneous"]))
p4=[F(base["rows"][1]["error_floor"]),F(four["error"][1])]
row=next(c for c in data("budget") if c["x"]=="1/2")["levels"][1]
assert row["N"]==5 and base["rows"][1]["N"]==4
p5=list(map(F,row["interval"]))
def gap(p):
    return float((p[0]-pstar[1])*10**6),float((p[1]-pstar[0])*10**6)
assert gap(p5)[1]<100<gap(p4)[0]<gap(p4)[1]<250<gap(p3)[0]
def xmap(t):
    return 256+t*.73
for t in range(0,301,50):
    x=xmap(t)
    C.setDash([2,2] if t in (100,250) else [])
    line(x,39,x,119,rose if t in (100,250) else light,.8 if t in (100,250) else .35)
    C.setDash([])
    txt(x,27,str(t),7.6,rose if t in (100,250) else grey,"center")
for n,y,p in [(3,105,p3),(4,78,p4),(5,51,p5)]:
    a,b=map(xmap,gap(p))
    txt(245,y-3,str(n),9,ink,"right",True)
    if n!=3:
        line(a,y,b,y,sea,3)
        line(a,y-4,a,y+4,sea,1.3)
        line(b,y-4,b,y+4,sea,1.3)
    else:
        C.setFillColor(HexColor(ink))
        C.circle((a+b)/2,y,3,stroke=0,fill=1)
txt(222,123,"States",7.6,grey)
txt(xmap(100),123,"5 needed",7.6,rose,"center",True)
txt(xmap(250),123,"4 needed",7.6,rose,"center",True)
line(256,39,xmap(335),39,grey,.65)
txt(378,9,"Excess probability per million decisions",8,ink,"center")
C.showPage()
C.save()
