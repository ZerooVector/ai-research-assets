"""Alternative algebraic checks of splitting, aggregation and rejected coefficients."""
from budget import *
from fractions import Fraction as F
from math import isqrt,comb
from fast import verify,segment,S
from local_rate import knots

def split(x,edges):
    # Keep parallel streams separate.
    out=[[] for _ in x[:-1]]
    for i,j,P,N in edges:
        a,b=x[i],x[j]
        for h in range(i,j):
            u,v=x[h:h+2]
            p=(P*(b-u)+N*(u-a))/(v-u)
            n=(P*(b-v)+N*(v-a))/(v-u)
            out[h].append((h,h+1,p,n))
    return out

def balance(x,edges):
    net=[0]*len(x)
    drift=[0]*len(x)
    activity=F(0)
    for i,j,p,n in edges:
        net[i]+=p-n
        net[j]+=n-p
        drift[i]+=p*(x[j]-x[i])
        drift[j]+=n*(x[i]-x[j])
        activity+=p+n
    return net,drift,activity

def sqrtQ(a,s=10**35):
    if not a:
        return F(0),F(0)
    c=isqrt(a*s*s//1)
    assert c*c<=a*s*s<(c+1)**2
    return F(c,s),F(c+1,s)

def J(p,n):
    # Independent rational log bounds.
    if p<n:
        return J(n,p)
    t=(p-n)/(p+n)
    assert 0<=t<F(9,10)
    s=10**50
    a,b=t.numerator,t.denominator
    l=a*s//b
    h=l+1
    low=high=0
    for k in range(1,502,2):
        low+=2*l//k
        high+=2*h//k+1
        l=l*a*a//(b*b)
        h=h*a*a//(b*b)+1
    z=2*h/(503*(1-t*t))
    return (p-n)*F(low,s),(p-n)*(high+z)/s

def score(edges,f):
    lo=hi=F(0)
    for i,j,p,n in edges:
        v,w=J(p,n)
        r,s=sqrtQ(p*n)
        c=(p+n)*(f[i]**2+f[j]**2)/2
        lo+=v-c+2*r*f[i]*f[j]
        hi+=w-c+2*s*f[i]*f[j]
    return lo,hi

def model():
    # Non-nearest neighbour, parallel edges, a directed cycle, net flow reversal.
    x=list(map(F,['-1.44','-1.17','-.5','.36','.67','1.16']))
    e=[(0,3,1,5),(1,3,4,2),(0,1,4,1),(2,5,8,1),(0,4,1,3),
       (3,5,1,6),(3,4,2,5),(2,4,1,1),(2,5,3,1),(1,5,4,8)]
    e=[(i,j,F(p,63),F(n,63)) for i,j,p,n in e]
    pieces=split(x,e)
    parallel=sum(pieces,[])
    merged=[(k,k+1,sum(t[2] for t in part),sum(t[3] for t in part)) for k,part in enumerate(pieces)]
    f=[F(2)-u*u/16 for u in x]
    raw,ref,new=[balance(x,E) for E in [e,parallel,merged]]
    assert raw[:2]==ref[:2]==new[:2]
    assert raw[2]<new[2] and ref[2]==new[2]
    for i,j,p,n in merged:
        assert p-n==sum(raw[0][:i+1])
    assert min(p-n for i,j,p,n in merged)<0<max(p-n for i,j,p,n in merged)
    a,b,c=[score(E,f) for E in [e,parallel,merged]]
    assert a[0]>b[1] and b[0]>c[1]
    return dict(before=list(map(str,raw[0])),net=[str(p-n) for i,j,p,n in merged],
                drift=list(map(str,raw[1])),edges=[len(e),len(parallel),len(merged)],
                activity=[str(raw[2]),str(new[2])],remainder=[floor(t[0],17) for t in (a,b,c)])

def exact_knots(name):
    cells=[]
    d=data(name)
    knots(d,cells)
    # Evaluate all six polynomials at four rational arguments and compare with
    # the independently evaluated Bernstein sum (also on a strict subcell).
    count=0
    for cell in cells:
        x,h,F0,R,a,b,d,p,q,r,s,f=cell
        for u,w in [(Q(0),Q(1)),(Q(3,8),Q(1,8))]:
            z=segment(cell,u,w)
            for t in [Q(0),Q(1,3),Q(2,3),Q(1)]:
                v=u+t*w
                wgt=[comb(3,i)*t**i*(1-t)**(3-i) for i in range(4)]
                y=x+v*h
                H=F0+v*R
                A=a+v*b+v*v*d
                B=p+v*q+v*v*r+v**3*s
                truth=(y,H,H*H,A,y*A,B)
                for yy,zz in zip(truth,zip(*z,strict=True),strict=True):
                    assert abs(sum(w*g for w,g in zip(wgt,zz,strict=True))-yy*S)<=F(1,2)
                    count+=1
    return count

def rejected():
    b,limits=caps()
    out={}
    for name,fee in [('grade5.3e-06.json','5.3e-6'),('fine4.8e-06.json','4.8e-6')]:
        try:
            verify(data(name),Q('7e-7'),Q(fee),False,limits)
        except ArithmeticError as e:
            out[name]=dict(fee=fee,eps='7e-7',box=e.args[0][:6],status='not certified')
        else:
            raise ValueError('unexpected success')
    try:
        prove(data('boost9.6e-08.json'),Q('5e-7'),[])
    except ValueError as e:
        out['boost9.6e-08.json']=dict(eps='5e-7',point=e.args[0][0],status='cone rejected')
    else:
        raise ValueError('missing negative control')
    return out

if __name__=='__main__':
    if sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('python -B crosscheck.py [--write]')
    result=dict(model=model(),polynomials={n:exact_knots(n) for n in ['close5.5e-06.json','boost8e-08.json']},
                rejected=rejected())
    print(result)
    save('crosscheck.json',json.dumps(result,indent=2,sort_keys=True)+'\n')
