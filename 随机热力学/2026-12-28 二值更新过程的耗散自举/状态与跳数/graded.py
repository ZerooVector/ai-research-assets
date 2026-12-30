from pathlib import Path
import json,numpy as np
from tune import bias
from shift import solve

def make(x,penalty,location,multipliers):
    mid=(x[1:]+x[:-1])/2
    scales=np.interp(mid,location,multipliers)
    v=bias(x,penalty)*scales**(2/3)
    corr=np.interp(mid,[-1.36,-1.33,-1.308,-1.275,-1.2,-.85,-.4,-.29,.30,.343,.416,1.,1.13,1.16,1.18,1.20,1.22],[.54,.70,.785,.875,.958,.981,.982,.978,.93,.954,.985,.985,.995,1.,1.008,1.02,1.02])
    return v*corr

def trial(n,penalty,locations,multipliers,rounds=14):
    d=solve(n,16,lambda x:make(x,penalty,locations,multipliers),rounds=rounds)
    d.update(tax=penalty,location=locations,multipliers=multipliers)
    return d

if __name__=='__main__':
    locations=[-1.33,-1.318,-1.302,-1.245,-1.214,-1.133,-1.09,-.988,-.95,-.81,-.774,-.65,.65,.80,.83,.962,.994,1.07,1.098,1.145,1.167,1.199,1.208,1.22]
    multipliers=[3.,3.,2.58,2.58,1.94,1.94,1.60,1.60,1.31,1.31,1.11,1.11,1.11,1.11,1.25,1.25,1.54,1.54,1.95,1.95,2.57,2.57,3.8,3.8]
    for penalty in [4.5e-6,5.3e-6,3.8e-6]:
        d=trial(460,penalty,locations,multipliers)
        print(penalty,(d['history'][-1]['estimate']-2.711226868121)/(.35*penalty),flush=True)
        with open('grade'+str(penalty)+'.json','x',encoding='utf8',newline='\n') as fp:
            json.dump(d,fp)
            fp.write('\n')
