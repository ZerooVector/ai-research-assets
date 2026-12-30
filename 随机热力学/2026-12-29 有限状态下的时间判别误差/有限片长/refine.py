from engine import *

def refined(n,seed):
    e,co,L,y=setup(n);env=(n,e,co,L)
    d=json.loads(Path(f'run{n}_{seed}.json').read_text())[-1]
    y=np.array(d["y"])
    history=[]
    for grid,K,steps in [(503,21,35),(721,22,30),(1151,22,25),(1269,23,25),(1640,23,25),(2037,23,25),(2845,24,20),(3356,24,20)]:
        a=time.monotonic()
        F,p,t=mapping(y,env)
        lab=marks(env,t,grid);omega=max(1.02,round(max(F.sum(1)/p)+.007,3))
        f=lambda u:obj(u,env,lab,omega,K)
        loss,grad=f(y)
        res=minimize(f,y,method='L-BFGS-B',jac=True,options={'maxiter':steps,'ftol':2.3e-16,'gtol':2.e-12,'maxcor':40,'maxls':10})
        y=res.x
        F,p,t,j,h=network(y,env)
        assert np.max(F.sum(1)/p)<omega
        print(n,seed,grid,res.nit,res.nfev,'%.14f'%loss,'%.14f'%res.fun,'%.3g'%np.linalg.norm(grad),'%.3f'%(time.monotonic()-a),flush=True)
        history.append(dict(seed=int(seed),grid=grid,cut=K,steps=steps,omega=omega,mark=lab.tolist(),y=y.tolist(),F=F.tolist(),p=p.tolist(),t=t.tolist(),j=j.tolist(),h=h.tolist(),B=float(res.fun)))
        Path('refine%d_%d.json'%(n,seed)).write_text(json.dumps(history,indent=2)+'\n')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        n,seed=map(int,arg.split('_'))
        refined(n,seed)
