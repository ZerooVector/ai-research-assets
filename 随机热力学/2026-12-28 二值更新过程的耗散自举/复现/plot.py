"""SVG summary from certified integer endpoints. No numerical solver needed."""
import csv
from pathlib import Path
from band import baseline
from fractions import Fraction
root=Path(__file__).resolve().parent
def read(file,key):
    with (root/file).open(encoding="utf8") as f:
        return {r[key]:r for r in csv.DictReader(f)}
L=read("certified.csv","input")
U=read("witness_bounds.csv","states")
def low(k):
    return int(L[k]["lower_floor_12"])/10**12
def high(k):
    return int(U[str(k)]["high_ceil_12"])/10**12
rows=[("原稿基线",float(baseline(Fraction(1,20))[0]),high(91)),
      ("仅流量约束",low("candidate_960_-1.535.json"),high(91)),
      ("流量与谱正性",low("corrected_1280_17.0.json"),high(91)),
      ("再细分可行链",low("corrected_1280_17.0.json"),high(693))]
out=['<svg xmlns="http://www.w3.org/2000/svg" width="980" height="500" viewBox="0 0 980 500">',
     '<rect width="980" height="500" fill="#f8faf9"/>',
     '<g font-family="Segoe UI, Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#173047">']
def text(x,y,s,size=16,align="start",color="#173047",weight=400):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" fill="{color}" font-size="{size}" font-weight="{weight}">{s}</text>')
def line(x,y,x1,y1,color,w):
    out.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{color}" stroke-width="{w}"/>')
def tx(x):
    return 195+700*(x-2.70)/.03
text(35,48,"相同二值录像下的最低耗散",27,weight=650)
text(35,79,"三角环 q = 1/20     ·     原时钟每单位时间，熵以 k_B 为单位     ·     线段表示尚未排除的范围",16,color="#506679")
for j in range(7):
    v=2.70+.005*j
    x=tx(v)
    line(x,113,x,394,"#d9e3e5",1)
    text(x,419,f"{v:.3f}",15,"middle")
for i,(lab,l,r) in enumerate(rows):
    y=156+i*72
    color="#006b64" if i==3 else "#3c5f82"
    text(35,y+6,lab,18,color=color,weight=600 if i==3 else 400)
    line(tx(l),y,tx(r),y,color,6)
    for x in [l,r]:
        line(tx(x),y-9,tx(x),y+9,color,3)
        text(tx(x),y-16,f"{x:.6f}",16,"middle",color)
text(35,468,"左端由对偶证书给出，右端由具体网络给出。标注取六位小数，严格向外舍入值见数据表。",16,color="#506679")
out.append('</g></svg>')
(root/"bounds.svg").write_text("\n".join(out)+"\n",encoding="utf8",newline="\n")
