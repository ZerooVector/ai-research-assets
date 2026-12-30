from engine import *

def snapped(n,seed,upper):
    stages=json.loads(Path(f'refine{n}_{seed}.json').read_text())
    r=min(stages,key=lambda a:a["B"]);t=np.array(r['t']);e,co,L,y=setup(n);env=(n,e,co,L)
    cof=np.arange(max(2,upper//3),upper)/t[0]
    v=t[None,:]*cof[:,None];u=np.round(v)
    res=np.linalg.norm(u-v,axis=1)/cof
    select=u[res.argmin()].astype(int)
    curr=L@np.rint(10**8*np.array(r['y'])[:len(co)])
    curr=curr.astype(int)
    h=np.rint(1.e8*np.array(r['h'])).astype(int)
    F,t=flow(n,e,curr,select)
    p=F.sum(1)*h;p/=p.sum()
    scores=marks(env,t,1/(t[0]/select[0]))
    omega=1.05
    W=F/p[:,None]/omega
    A=W+np.diag(1-W.sum(1))
    val=1-oracle(A,p,scores,4*omega,29)[0]
    print(n,seed,select.max(),val,flush=True)
    return dict(n=n,seed=seed,limit=upper,cut=30,scale="21/20",current=curr.tolist(),weight=h.tolist(),score=select.tolist())
