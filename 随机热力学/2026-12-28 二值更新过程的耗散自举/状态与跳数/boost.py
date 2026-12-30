from pathlib import Path
import json,numpy as np
from tune import bias,seed
from shift import solve

def make(x,penalty):
    mid=(x[1:]+x[:-1])/2
    X=np.array(seed['x'])
    H=np.array(seed['H'])
    a=-np.array(seed['pl'])/(1-H[:-1]/4)
    q=np.maximum(.4,np.interp(mid,X[:-1],a))
    factor=np.interp(mid,[-1.36,-1.33,-1.31,-1.29,-1.25,-1.2,-1.1,-.45,-.31,.3,.375,.55,.83,1.,1.105,1.15,1.18,1.205,1.225],[.1,.48,.65,.76,.85,.926,.95,.957,.96,.921,.945,.95,.943,.936,.919,.884,.85,.73,.45])
    boost=np.interp(mid,[-1.35,-1.33,-1.31,-1.29,-1.25,-1.2,-1.1,-.8,-.45,-.31,.3,.39,.56,.88,.98,1.06,1.12,1.15,1.18,1.20,1.22],[2.1,1.92,1.57,1.372,1.191,1.114,1.09,1.083,1.088,1.086,1.003,1.075,1.085,1.093,1.104,1.127,1.168,1.247,1.461,1.803,2.30])
    return 2*np.sqrt((bias(x,2.)/3)**3*(2*penalty/q))*factor*boost

def trial(n,penalty,rounds=14):
    d=solve(n,16,lambda x:make(x,penalty),rounds=rounds)
    d.update(tax=penalty)
    return d

if __name__=='__main__':
    for penalty in [8.e-8,9.6e-8]:
        d=trial(520,penalty)
        print(penalty,(d['history'][-1]['estimate']-2.711226868121)/(.35*penalty),flush=True)
        with open('boost'+str(penalty)+'.json','x',encoding='utf8',newline='\n') as fp:
            json.dump(d,fp)
            fp.write('\n')
