"""Check the raw generator, its time reversal, the original clock and a five-state witness."""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parent
fixed=ROOT.parent/'固定驱动'
sys.path.insert(0,str(fixed))
from validation import it, I, D, zero, log, check

def read(pair):
    lo,hi=[Q(w)*D for w in pair]
    assert lo.denominator==hi.denominator==1
    return I(int(lo),int(hi))

def overlap(x,y):
    assert x.lo<=y.hi and x.hi>=y.lo

def residuals(Q0,pi):
    errors=[]
    def test(v):
        errors.append(max(abs(v.lo),abs(v.hi)))
        zero(v,40)
    test(sum(pi)-1)
    for i,row in enumerate(Q0):
        test(sum(row))
        assert pi[i].lo>0
        for j,q in enumerate(row):
            if j!=i:
                assert q.lo>=0 and ((q.lo>0 and Q0[j][i].lo>0) or q.lo==q.hi==Q0[j][i].lo==Q0[j][i].hi==0)
        test(sum(p*r[i] for p,r in zip(pi,Q0,strict=True)))
    test(Q0[0][0]+it(21)/20)
    rate=it(21)/40
    a=it(19)/21
    visit=sum(pi[i]*Q0[i][0] for i in [1,2,3])
    test(visit-it(7)/20)
    T=[[x/rate for x in row[1:]] for row in Q0[1:]]
    y=[it(1)]*3
    g=[it(1),it(-1)]
    for _ in range(12):
        g.append(-4*g[-1]-(3+a*a)*g[-2])
    for n in range(11):
        test(sum(p*v for p,v in zip(pi[1:],y,strict=True))*3/2-g[n])
        test(sum(p*v for p,v in zip(Q0[0][1:],y,strict=True))*20/21+g[n+1])
        y=[sum(c*v for c,v in zip(row,y,strict=True)) for row in T]
    V=it(0)
    for i in range(4):
        for j in range(i):
            if Q0[i][j].lo:
                u,v=pi[i]*Q0[i][j],pi[j]*Q0[j][i]
                V+=(u-v)*log(u/v)
    return V,dict(tests=len(errors),largest=I(max(errors),max(errors)).pair(51),entropy=V.pair(44))

def audit(data):
    nw=data['network']
    Q0=[list(map(read,row)) for row in nw['generator']]
    pi=[it(1)/3]+[2*read(w)/3 for w in nw['mu']]
    rev=[[pi[j]*Q0[j][i]/pi[i] for j in range(4)] for i in range(4)]
    V,plus=residuals(Q0,pi)
    R,minus=residuals(rev,pi)
    for v in [V,R]:
        overlap(v,read(nw['clock']))
    inputs=json.loads((fixed/'proposal.json').read_bytes())
    old,five=map(check,inputs[:2])
    assert old['states']==4 and five['states']==5
    assert read(old['value']).lo>V.hi
    V3=it(19)/20*log(it(20))
    delta=V-read(five['value'])
    assert delta.lo>it('0.02243067037475').hi
    assert (V3-V).lo>it('0.0799492').hi
    return dict(forward=plus,reverse=minus,V3=V3.pair(44),V4=V.pair(44),V5_witness=five['value'],
                three_to_four=(V3-V).pair(43),four_to_witness=delta.pair(28),
                old_minus_optimum=(read(old['value'])-V).pair(28))

if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError("Use python -B independent.py [--write]. Do not use -O.")
    data=json.loads((ROOT/'four.json').read_bytes())
    result=audit(data)
    print(result)
    path=ROOT/'checks.json'
    txt=json.dumps(result,indent=2)+'\n'
    if sys.argv[1:]:
        path.write_text(txt,encoding='utf8',newline='\n')
    else:
        assert path.read_text(encoding='utf8')==txt
