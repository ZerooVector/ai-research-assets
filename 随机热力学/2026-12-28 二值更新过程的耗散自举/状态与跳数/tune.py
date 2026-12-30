from pathlib import Path
import json, numpy as np
from shift import solve
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"固定驱动"))
import dual_search

ROOT=Path(dual_search.__file__).parent
seed=json.load(open(ROOT/'dual_input.json'))['test750.json']

def bias(x,penalty=1.e-5,seed=seed):
    X=np.array(seed['x'])
    H=np.array(seed['H'])
    f=np.sqrt(H)
    a=-np.array(seed['pl'])/(1-H[:-1]/4)
    g=np.gradient(f,X)
    c=np.gradient(g,X)
    K=(f[:-1]*a*a/4-g[:-1]*a-c[:-1])**2/12/(abs(a)+1.e-10)
    h=(x[1:]+x[:-1])/2
    R=3*(penalty/2)**(2/3)*np.interp(h,X[:-1],K**(1/3))
    fac=np.interp(h,[-1.334,-1.304,-1.24,-.8,-.45,-.29,.29,.4,.55,.7,.85,1.,1.1,1.15,1.195,1.218,1.222],[.8,.92,.96,.965,.97,.95,1.54,1.43,1.36,1.27,1.17,1.066,.996,.93,.79,.58,.4])
    return np.where(((h>-1.33)&(h<-.3))|((h>.302)&(h<1.215)),R*fac,0.)

def run(penalty,n,rounds):
    data=solve(n,16,lambda y:bias(y,penalty),rounds=rounds)
    data['tax']=penalty
    print('predicted effective length',(data['history'][-1]['estimate']-2.711226868121)/(.35*.906*penalty),flush=True)
    return data

if __name__=='__main__':
    for penalty in [9.e-6,6.e-6,12.e-6]:
        d=run(penalty,360,14)
        with open('gate'+str(penalty)+'.json','x',encoding='utf8',newline='\n') as fp:
            json.dump(d,fp,indent=2)
            fp.write('\n')
