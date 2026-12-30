from pathlib import Path
import json,numpy as np
from tune import bias,seed
from shift import solve

def make(x,penalty,location,multipliers):
    mid=(x[1:]+x[:-1])/2
    scales=np.interp(mid,location,multipliers)
    v=bias(x,penalty)*scales**(2/3)
    corr=np.interp(mid,[-1.36,-1.33,-1.308,-1.275,-1.2,-.85,-.4,-.29,.30,.343,.416,1.,1.13,1.16,1.18,1.20,1.22],[.54,.70,.785,.875,.958,.981,.982,.978,.93,.954,.985,.985,.995,1.,1.008,1.02,1.02])
    adj=np.interp(mid,[-1.34,-1.31,-1.28,-1.246,-1.212,-1.157,-1.132,-1.10,-1.03,-.996,-.955,-.86,-.81,-.77,-.70,-.53,-.33,.30,.4,.56,.69,.8,.82,.88,.94,.988,1.,1.04,1.065,1.095,1.099,1.13,1.145,1.163,1.166,1.17,1.18,1.20,1.22],[1.21,1.18,1.07,.967,.98,1.006,.974,.973,1.017,.982,.983,1.018,.969,.984,1.024,1.024,1.032,1.03,1.02,1.02,1.02,.99,.99,1.023,1.008,.965,.999,1.021,.946,.936,1.,1.008,.976,.935,.945,1.,1.,.969,1.])
    cutoff=np.interp(mid,[-1.35,-1.318,-1.29,-1.25,-1.23,-1.15,-1.12,-.99,-.81,-.7,-.4,.35,.45,.73,.8,.94,.991,1.025,1.063,1.074,1.099,1.12,1.143,1.154,1.168,1.18,1.19,1.202,1.208,1.23],[.965,.959,1,.991,.992,1.,.989,.993,.99,1.003,1.01,1.008,1.006,1.003,.995,1,.99,1.008,.991,.966,.967,1.01,.989,.946,.947,1.,1.,.946,.93,.915])
    X=np.array(seed['x'])
    H=np.array(seed['H'])
    a=-np.array(seed['pl'])/(1-H[:-1]/4)
    q=np.maximum(.4,np.interp(mid,X[:-1],a))
    factor=np.interp(mid,[-1.36,-1.33,-1.31,-1.29,-1.25,-1.2,-1.1,-.45,-.31,.3,.375,.55,.83,1.,1.105,1.15,1.18,1.205,1.225],[.1,.48,.65,.76,.85,.926,.95,.957,.96,.921,.945,.95,.943,.936,.919,.884,.85,.73,.45])
    return 2*np.sqrt((bias(x,2.)/3)**3*(2*penalty/q))*factor

def trial(n,penalty,locations,multipliers,rounds=14):
    d=solve(n,16,lambda x:make(x,penalty,locations,multipliers),rounds=rounds)
    d.update(tax=penalty,location=locations,multipliers=multipliers)
    return d

if __name__=='__main__':
    locations=[-1.33,-1.318,-1.302,-1.245,-1.214,-1.133,-1.09,-.988,-.95,-.81,-.774,-.65,.65,.80,.83,.962,.994,1.07,1.098,1.145,1.167,1.199,1.208,1.22]
    multipliers=[3.,3.,2.58,2.58,1.94,1.94,1.60,1.60,1.31,1.31,1.11,1.11,1.11,1.11,1.25,1.25,1.54,1.54,1.95,1.95,2.57,2.57,3.8,3.8]
    for penalty in [8.8e-8,1.2e-7,1.95e-7]:
        d=trial(520,penalty,locations,multipliers)
        print(penalty,(d['history'][-1]['estimate']-2.711226868121)/(.35*penalty),flush=True)
        with open('speed'+str(penalty)+'.json','x',encoding='utf8',newline='\n') as fp:
            json.dump(d,fp)
            fp.write('\n')
