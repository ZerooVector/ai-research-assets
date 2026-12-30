"""Interval test of each one-point extension; only the standard library."""
from families import *


def cases(data):
    X=data["x"]+[-1,1];n=len(X)-2;D=data["sqrt_d"]
    kappa=min((X[i]-X[j])**2 for i,j,c in data["edges"] if X[i]!=X[j])/8
    out=[];sq=[it(0)]*n
    for i,j,c in data["edges"]:
        delta=X[j]-X[i]
        a=it(kappa/delta**2 if delta else Q(1,4))
        b=it(0) if not delta else (1-4*a).sqrt()
        for m in (-1,1):
            t=(1+m*b)/2;q=(it(c)/(2*a)).sqrt()
            u=[it(0)]*n;tau=[it(0)]*2
            for k,v in [(i,q*(1-t)),(j,q*t)]:
                if k<n:
                    u[k]=v/D
                    sq[k]+=u[k]**2
                else:tau[k-n]=2*v
            y=X[i]+delta*t
            ev=q*a*delta**2
            ey=ev*(X[i]+X[j]+y)
            if delta:assert ev.lo>0 and ey.sign()!=0
            out.append(((i,j,m),u,tau,ev,ey))
    R=max((v+data["A"][i][i]).hi//bimodal.D for i,v in enumerate(sq))+2
    for i,w in enumerate(sq):
        u=[it(0)]*n
        u[i]=(it(R)-data["A"][i][i]-w).sqrt()
        out.append(((i,i,0),u,[it(0),it(0)],it(0),it(0)))
    return kappa,R,out


def direction(A,B,h,f,u,tau,r,eta):
    a=[]
    for i in (0,1):
        z=plus(mul(u,dot(u,f[i])/2),mul(row(A,u),tau[i]),mul(f[i],-r/2),
               mul(plus(row(B,h[i]),mul(u,2),[it(1)]*len(u)),eta))
        a.append(row(B,z))
    return a


def coef(data,A,h,J):
    n=len(A);B=inverse(A);f=[row(A,v) for v in h]
    kappa,R,trials=cases(data)
    r=it(R)/len(trials)
    _,_,V,Y=fields(h)
    T=metric(A,h,J)
    U=scale(unit(n),0)
    dV=[it(0)]*n;dY=dV[:]
    ef=[dV[:],dV[:]];signed=it(0)
    pos=it(0);total=it(0);dvol=it(0)
    for label,u,tau,ev,ey in trials:
        a=direction(A,B,h,f,u,tau,r,it(0))
        U=add(U,outer(u,u))
        for l in (0,1):ef[l]=plus(ef[l],mul(u,tau[l]))
        g=[plus(v,mul(u,-dot(u,t)/2-b)) for v,t,b in zip(a,h,tau)]
        z=[dot(u,t)+b for t,b in zip(h,tau)]
        _,_,dv,dy=fields([[z[0]],[z[1]]])
        zero(dv[0]-dot(u,V)-ev);zero(dy[0]-dot(u,Y)-ey)
        rt,x,_,_=fields(h)
        dr=[(l+r0)/2 for l,r0 in zip(*g)]
        dx=[((m-l)/2-y*t)/q for l,m,y,t,q in zip(*g,x,dr,rt)]
        dv0=[t*(1-y*y)-2*y*v*q for t,y,v,q in zip(dr,x,dx,rt)]
        dy0=[t*y+v*z0 for t,y,v,z0 in zip(dv0,x,V,dx)]
        p=plus(dv0,mul(u,dv[0]-dot(u,V)/2))
        q=plus(dy0,mul(u,dy[0]-dot(u,Y)/2))
        dV=plus(dV,p);dY=plus(dY,q)
        d=dot(a[0],f[1])+dot(a[1],f[0])-it(3)/4*sum(tau[i]*dot(u,f[1-i]) for i in (0,1))
        dvol+=d
        val=K*(dot(p,row(J,Y))+dot(q,row(J,V))+ev*ey*ey.sign())-2*L*dot(p,row(B,V))-T*d/3
        total+=val;pos+=K*ev*ey*ey.sign();signed+=K*ev*ey
    verify(U,add(scale(unit(n),R),A,-1))
    verify(ef,f)
    verify([dV,dY],[[it(0)]*n]*2)
    zero(dvol+dot(f[0],f[1])/2)
    zero(total-pos-T*dot(f[0],f[1])/6)
    assert total.lo>0 and pos.lo>0
    return {"R":R,"kappa":kappa,"fast_abs":pos.pair(26),"fast_signed":signed.pair(26),
            "volume_derivative":dvol.pair(26),"predicted":total.pair(26)},r,trials


def extension(A,h,J,tr,r,eta,Lam,s,repair=True,diagnose=False):
    label,u,tau,ev,ey=tr
    n=len(A);f=[row(A,v) for v in h];B=inverse(A)
    comp=[any(b.lo>0 and q.lo>0 for b,q in zip(rr,u)) for rr in B]
    Z=[t+int(ok)/Lam**3 for t,ok in zip(u,comp)]
    w=row(inverse(add(unit(n),A,-1/Lam)),Z)
    a=direction(A,B,h,f,u,tau,r,eta)
    ffast=[t+(eta-(it(3)/4*dot(u,f[j]) if tau[1-j].lo>0 and repair else 0))/Lam for j,t in enumerate(tau)]
    g=(1-s*s*normsq(w)).sqrt()
    O=[r0+[-s*t] for r0,t in zip(add(unit(n),outer(w,w),-s*s/(1+g)),w)]
    O.append(mul(w,s)+[g])
    verify(mm(O,transpose(O)),unit(n+1))
    H=[row(O,plus(v,mul(b,s*s))+[s*z]) for v,b,z in zip(h,a,ffast)]
    M=mm(mm(O,diag(add(A,B,-eta*s*s),Lam)),transpose(O))
    # Components disjoint before the rotation stay disjoint, exactly.
    for i in range(n):
        for j in range(i):
            if B[i][j].lo<=0:
                zero(M[i][j]);M[i][j]=M[j][i]=it(0)
        if not comp[i]:
            zero(M[i][n]);M[i][n]=M[n][i]=it(0)
    V=dot(H[0],row(M,H[1]))
    if V.lo<=0:return None
    H=[mul(v,(3/V).sqrt()) for v in H]
    fastest=ey.sign() or 1
    Qnew=mm(mm(O,diag(J,fastest)),transpose(O))
    if min(y.lo for v in H for y in v)<=0:return None
    endpoints=[row(M,t) for t in H]
    if diagnose:
        x=min((y for v in endpoints for y in v),key=lambda t:t.lo)
        y=max((M[i][j] for i in range(len(M)) for j in range(i)),key=lambda t:t.lo)
        return {"minimum_Ah":x.pair(66),"maximum_Aij":y.pair(66)}
    if min(y.lo for v in endpoints for y in v)<=0:return None
    for i in range(n+1):
        for j in range(i):
            if M[i][j].hi>0:return None
            linked=comp[j] if i==n else B[i][j].lo>0
            if linked and M[i][j].hi>=0:return None
    verify(mm(M,Qnew),mm(Qnew,M))
    verify(mm(Qnew,Qnew),unit(n+1))
    zero(dot(H[0],row(M,H[1]))-3)
    return M,H,Qnew,metric(M,H,Qnew)


transpose=tr
GUIDED={"eta":"1e-8","Lambda":"1e18","s":"1e-28"}


def batch(name,params=GUIDED,repair=True):
    data,A,h,J=graph(name)
    T=metric(A,h,J)
    info,r,tests=coef(data,A,h,J)
    eta,Lam,s=[it(params[k]) for k in ("eta","Lambda","s")]
    total=it(0);rows=[]
    for test in tests:
        ans=extension(A,h,J,test,r,eta,Lam,s,repair)
        assert ans is not None,(name,test[0])
        M,H,Qn,t=ans
        gain=(t-T)/(s*s)
        total+=gain
        rows.append({"trial":test[0],"change_per_s2":gain.pair(19)})
    low=[Q(r["change_per_s2"][0]) for r in rows]
    hi=[Q(r["change_per_s2"][1]) for r in rows]
    if repair:assert total.lo>0
    return dict(source=data,parameters=params,repair=repair,limiting_sum=info,count=len(rows),
                tested_sum=total.pair(19),positive=sum(c>0 for c in low),negative=sum(c<0 for c in hi),
                trials=rows)


if __name__=="__main__":
    out=[]
    for name in CASES:
        rowdata=batch(name)
        print(name,rowdata["count"],rowdata["positive"],rowdata["tested_sum"],flush=True)
        out.append(rowdata)
    emit("rotation.json",out)
