"""Exact state and jump exclusions at a list of original-clock targets."""
import sys
from pathlib import Path
from fractions import Fraction as Q
import json
from local_rate import prove,hlow
from fast import verify
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'固定驱动'
C=Q(7,20)
UP=Q('2.711226868121')
T=Q('.906')
if not __debug__:
    raise RuntimeError("Use Python without -O.")

def data(p):
    return json.loads((ROOT/p).read_bytes(),parse_float=Q)

def floor(v,d=12):
    i,j=divmod(v*10**d//1,10**d)
    return str(i)+'.'+str(j).zfill(d)

def caps():
    v=4*C*(T*sum(T**(2*i+1)/(2*i+1) for i in range(110))+hlow)
    assert v>Q('2.7123')
    rows=[]
    for p in sorted(ROOT.glob('net*.json')):
        r=data(p)
        assert r['price']>0 and r['target']!=0
        result=prove(r,Q('1e-6'),[])
        b=(UP-Q(result['rate']))/C/r['price']
        cut=Q(-(-b*100000//1),100000)
        assert T>cut>=b>0
        result.update(input=p.name,target=str(r['target']),price=str(r['price']),cap=str(cut))
        rows.append(result)
    assert len(rows)==10
    limits=sorted([(Q(r['target']),Q(r['cap'])) for r in rows],key=lambda v:v[1])
    return dict(reference=floor(UP),total_variation=str(T),above_T=floor(v),cuts=rows),limits

def build():
    bound,limits=caps()
    states={}
    jumps={}
    for name,eps,fee,q in [('gate6e-06.json','5e-7','0.000005436',False),
                           ('close5e-06.json','3e-7','4.88e-6',True),
                           ('close5.5e-06.json','4e-7','5.35e-6',True)]:
        result=verify(data(name),Q(eps),Q(fee),False,limits if q else ())
        # Without split cuts use the global .906 in every gap.
        result['partitioned']=q
        w=(Q(result['rate'])-UP)/C/Q(fee)
        result.update(effective=floor(w,8),minimum_states=w//1+3)
        states[name]=result
        print('state',name,result['minimum_states'],result['effective'],flush=True)
    for name,eps,fee in [('speed8.8e-08.json','5e-7','8.8e-8'),('speed1.2e-07.json','5e-7','1.2e-7'),
                         ('boost8e-08.json','2e-7','7.86e-8'),('boost9.6e-08.json','8e-7','9.6e-8')]:
        result=verify(data(name),Q(eps),Q(fee),False,(),True)
        w=(Q(result['rate'])-UP)/C/Q(fee)
        result.update(jumps=floor(w,8),rate_in_B=floor((w+1)*21/40,8))
        jumps[name]=result
        print('jump',name,result['jumps'],result['rate_in_B'],flush=True)
    assert min(r['minimum_states'] for r in states.values())>=37
    assert min(r['minimum_states'] for r in states.values() if r['partitioned'])>=48
    assert max(Q(r['jumps']) for r in jumps.values())>1325
    return dict(variation=bound,states=states,jumps=jumps)

def tables(b):
    piv=data(OLD/'pivot.json')
    ext=data(OLD/'extension.json')
    models=[(z['states'],Q(z['rate'][1]),Q(z['jumps'][0])) for z in piv+ext]
    assert models[-1][0]==457 and models[-1][1]<UP
    def price(r):
        return Q(r['rate']),Q(r['fee'])
    def gap(N,split=True):
        v=max(price(r)[0]-C*price(r)[1]*(N-2) for r in b['states'].values()
              if split==r['partitioned'])
        return min(v,UP) if split else min(v,Q('2.7123'))
    assert gap(47,True)==UP
    assert gap(36,False)>UP
    rows=['states,unpartitioned_lower,partitioned_raw,conditional_cap']
    for n in range(3,54):
        raw=max(price(r)[0]-C*price(r)[1]*(n-2) for r in b['states'].values() if r['partitioned'])
        rows.append(','.join((str(n),floor(gap(n,False),15),floor(raw,15),floor(gap(n),15))))
    values=['witness_states,target,internal_jumps_above,original_exit_rate_above,actual_jumps_floor,certificate']
    for n,z,actual in models:
        upper=Q(-(-z*10**12//1),10**12)
        G,key=max(((price(v)[0]-upper)/C/price(v)[1],k) for k,v in b['jumps'].items())
        assert G<actual
        values.append(','.join([str(n),floor(upper),floor(G,4),floor((G+1)*21/40,6),floor(actual,2),key]))
    return '\n'.join(rows)+'\n','\n'.join(values)+'\n'

def save(n,text):
    p=ROOT/n
    if sys.argv[1:]:
        p.write_text(text,encoding='utf8',newline='\n')
    else:
        assert p.read_text(encoding='utf8')==text

if __name__=='__main__':
    if sys.argv[1:] not in ([],['--write']):
        raise SystemExit('python -B budget.py [--write]')
    results=build()
    r,t=tables(results)
    save('budget.json',json.dumps(results,indent=2,sort_keys=True)+'\n')
    save('state.csv',r)
    save('jump.csv',t)
    print(t)
