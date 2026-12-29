// Adaptive cover of a continuum of contrasts, with one tail break.
// The grid and the mathematical bounds are documented alongside the code.
using System;
using System.Globalization;
using static System.Math;
using Wide = System.Int128;

public partial class CountRange {
    const int bits=48;
    const long S=1L<<bits;
    static long Dn(long a,long b) => checked((long)(((Wide)a*b)>>bits));
    static long Up(long a,long b) => checked((long)((((Wide)a*b)+S-1)>>bits));
    static long Div(long a,long b) {
        if (b<=0) throw new Exception("nonpositive divisor");
        Wide x=(Wide)a*S;
        return checked((long)((x-(x<0 ? b-1 : 0))/b));
    }
    static long Root(long u) {
        if (u<0) throw new Exception("negative radicand");
        Wide v=(Wide)u*S;
        long m=checked((long)Sqrt((double)v));  // seed only
        while ((Wide)m*m>v) m--;
        while ((Wide)(m+1)*(m+1)<=v) m++;
        return m;
    }

    // Horner's rule for 2*atanh((x-1)/(x+1)), 1<=x<=2.
    // 17 terms; the omitted positive tail is less than one unit.
    static long LogUnit(long x) {
        if (x<S||x>2*S) throw new Exception("log range");
        long t=Div(x-S,x+S), t2=Dn(t,t);
        long a=S/33;
        for(int k=31;k>=1;k-=2) a=S/k+Dn(t2,a);
        return 2*Dn(t,a);
    }
    static readonly long l2=LogUnit(2*S);

    readonly struct I {
        public readonly long l,h;
        public I(long a,long b){if(a>b)throw new Exception("interval order");l=a;h=b;}
        public static implicit operator I(int a)=>new I(a*S,a*S);
        public static I Rat(long a,long b){
            if (b<=0) throw new Exception("bad rational");
            Wide x=(Wide)a*S;
            return new I(checked((long)((x-(x<0?b-1:0))/b)),checked((long)((x+(x>0?b-1:0))/b)));
        }
        public static I operator +(I x,I y)=>new I(x.l+y.l,x.h+y.h);
        public static I operator -(I x)=>new I(-x.h,-x.l);
        public static I operator -(I x,I y)=>x+(-y);
        public static I operator *(I x,I y){
            if(x.l>=0){
                if (y.l>=0) return new I(Dn(x.l,y.l),Up(x.h,y.h));
                return new I(Dn(x.h,y.l),Up(y.h<0?x.l:x.h,y.h));
            }
            if(x.h<=0)return (-x)*(-y);
            return new I(Min(Dn(x.l,y.h),Dn(x.h,y.l)),Max(Up(x.l,y.l),Up(x.h,y.h)));
        }
        public static I operator /(I x,I y){
            if(y.l<=0) throw new Exception("divisor not positive");
            return new I(Div(x.l,x.l<0?y.l:y.h),-Div(-x.h,x.h<0?y.h:y.l));
        }
        public I Sq() {
            var v=AbsI();
            return new I(Dn(v.l,v.l),Up(v.h,v.h));
        }
        public I SqrtI()=>new I(Root(l),Root(h)+1);
        public I Hull(I other)=>new I(Min(l,other.l),Max(h,other.h));
        public I Intersect(I other)=>new I(Max(l,other.l),Min(h,other.h));
        public I AbsI()=> l>=0?this:h<=0?-this:new I(0,Max(-l,h));
        static I LogAt(long x){
            if(x<=0)throw new Exception("log of nonpositive value");
            int k=0;
            while(x<S){x*=2;--k;}
            while(x>2*S){x>>=1;++k;}
            long z=LogUnit(x)+k*l2;
            long pad=64*(1+Abs(k));
            return new I(z-pad,z+pad);
        }
        public I LogI()=>new I(LogAt(l).l,LogAt(h).h);
        public override string ToString()=>string.Format(CultureInfo.InvariantCulture,"[{0:G9},{1:G9}]",(double)l/S,(double)h/S);
        public I AtanhI()=>((1+this)/(1-this)).LogI()/2;
    }


    static I Rat(long a,long b)=>I.Rat(a,b);
    static I At(long x)=>new I(x,x);
    static I Unit=new I(0,S);
    static I Zero=0,One=1;
    static I Sq(I x)=>x.Sq();
    static I R(I a)=>a.SqrtI();
    static I AbsI(I a)=>a.AbsI();
    static I Pos(I a) {
        if(a.l<=0)throw new ArithmeticException("not positive "+a);
        return a;
    }
    static I Range(long a,long b,long scale)=>new I(Rat(a,scale).l,Rat(b,scale).h);
    readonly struct U {
        public readonly I x,a,b;
        public U(I X,I A,I B){x=X;a=A;b=B;}
        public static implicit operator U(int x)=>new U(x,0,0);
        public static implicit operator U(I x)=>new U(x,0,0);
        public static U operator +(U u,U v)=>new U(u.x+v.x,u.a+v.a,u.b+v.b);
        public static U operator -(U u)=>new U(-u.x,-u.a,-u.b);
        public static U operator -(U u,U v)=>u+(-v);
        public static U operator *(U u,U v)=>new U(u.x*v.x,u.a*v.x+u.x*v.a,u.b*v.x+2*u.a*v.a+u.x*v.b);
        public static U operator /(U u,U v) {
            I x=u.x/v.x, a=(u.a-x*v.a)/v.x;
            return new U(x,a,(u.b-x*v.b-2*a*v.a)/v.x);
        }
        public U Atanh(){
            I p=1/(1-Sq(x));
            return new U(x.AtanhI(),p*a,p*(b+2*x*p*Sq(a)));
        }
        public U Sqrt(){
            I y=R(x),t=a/(2*y);
            return new U(y,t,(b-2*Sq(t))/(2*y));
        }
        public U Tight(I c,I span){
            return new U(x.Intersect(c+span*a),a,b);
        }
        public U Tight(U c,I span){
            return new U(x.Intersect(c.x+span*c.a+Sq(span)*b/2),a.Intersect(c.a+span*b),b);
        }
    }
    static U Control(U d,U g){
        U z=d*d,r=1-z,W=g*g-z;
        U m=r*((d.Atanh()+(d/g).Atanh())/d-g/W);
        return m*m+4*z*(g+1)*(g+z)/(W*W)-1;
    }
    static I RootG(I d){
        long l=2*S,h=3*S;
        if(Control(d,At(l)).x.l<=0||Control(d,At(h)).x.h>=0)
            throw new ArithmeticException("initial root bracketing "+d);
        for(int j=0;j<52&&h-l>4;j++){
            long m=(l+h)/2;
            I v=Control(d,At(m)).x;
            if(v.h<0) h=m;
            else if(v.l>0)l=m;
            else {
                long k=8;
                while(k<h-l){
                    if(Control(d,At(m-k)).x.l>0&&Control(d,At(m+k)).x.h<0)
                        return new I(Max(l,m-k),Min(h,m+k));
                    k*=2;
                }
                break;
            }
        }
        return new I(l,h);
    }
    static U Curve(I v,I G){
        // Implicit differentiation. Extend the enclosure from a verified centre.
        U d=new U(v,1,0),g=new U(G,1,0);
        I dot=Control(d,G).a/Pos(-Control(v,g).a);
        I dd=Control(d,new U(G,dot,0)).b/Pos(-Control(v,g).a);
        return new U(G,dot,dd);
    }
    static U Contact(I v){
        long mid=(v.l+v.h)/2;
        var G=RootG(At(mid));
        var c=Curve(At(mid),G);
        if(v.h-v.l<=1) return Curve(v,RootG(v));
        var span=v-At(mid);
        I all=G+span*4;
        U ec=Curve(v,all);
        if(ec.a.l<=0||ec.a.h>=4*S)throw new ArithmeticException("bootstrap "+v+" "+ec.a);
        for(int j=0;j<2;j++){
            all=ec.Tight(c,span).x;
            ec=Curve(v,all).Tight(c,span);
        }
        return ec;
    }

    // Fixed decimal grid in d, k=g-g_s. K is the maximum k in a strip.
    I rate=0,change=0,cut=0,roof=0;
    readonly struct ContactData {
        public readonly U G,Q,N,R,D;
        public ContactData(I d,bool along){
            U g=Contact(d);
            U v=new U(d,1,0),z=v*v,r=1-z;
            U W=g*g-z,B=(g+z)/W;
            U m=r*((v.Atanh()+(v/g).Atanh())/v-g/W),u=2*B/(1+m);
            U K=W+2*z*(1+g),Z=W+2*z+2*g+2*g*r*u-u*u*z*r;
            U q=(K+z*r*u*(u+2))/Z,n=(W-2*z*u*(g+1)-z*r*u*u)/(W*Z);
            G=along?g:(U)g.x;
            Q=along?q:(U)q.x;
            N=along?n:(U)n.x;
            R=along?r:(U)r.x;
            D=along?v:(U)v.x;
        }
        public ContactData(ContactData big,ContactData centre,I span){
            G=big.G.Tight(centre.G,span);
            Q=big.Q.Tight(centre.Q,span);
            N=big.N.Tight(centre.N,span);
            R=big.R;D=big.D;
        }
        public ContactData(ContactData a){
            G=a.G.x;Q=a.Q.x;N=a.N.x;R=a.R.x;D=a.D.x;
        }
    }
    readonly partial struct Param {
        public readonly U d,z,r,s,g,t,f,q,n,W,P,E,J,D,L,Y,C,K,F0,A0;
        public Param(ContactData b0,U k,I scale,I dn){
            d=b0.D;z=d*d;r=b0.R;s=r.Sqrt();g=b0.G+k;
            t=g+d;f=g-d;W=f*t;
            q=b0.Q+k*(scale*r);n=b0.N+dn*k;
            P=(g+q)/W;E=g*P-1;J=(1+g)*P-1+n*r;
            D=1+r*((d.Atanh()+(d/g).Atanh())/d-P-n);
            C=2*(2-D);K=g*g+z+2*g*z;
            L=E+n*(g-z);
            Y=z*J+r*L;
            F0=1+t*(P+n*(1+g))/(1-n*W);
            A0=P*d-(d/g).Atanh();
        }
        public Param(Param p,Param c,I span){
            d=p.d;z=p.z;r=p.r;s=p.s;g=p.g;t=p.t;f=p.f;
            q=p.q.Tight(c.q,span);n=p.n.Tight(c.n,span);
            W=p.W.Tight(c.W,span);P=p.P.Tight(c.P,span);
            E=p.E.Tight(c.E,span);J=p.J.Tight(c.J,span);
            D=p.D.Tight(c.D,span);L=p.L.Tight(c.L,span);
            Y=p.Y.Tight(c.Y,span);C=p.C.Tight(c.C,span);
            K=p.K.Tight(c.K,span);F0=p.F0.Tight(c.F0,span);
            A0=p.A0.Tight(c.A0,span);
        }
    }


    I hRadius=0,mRadius=0,tilt=0;
    const long M=1000000L;
    long nearTests, minNear=long.MaxValue;
    static void Pieces(Param p,I rho,I x,out I u,out I h,out I F,out I L){
        if(x.l>=0){u=0;h=(p.q.x-1)*Sq(x)/2;F=0;L=0;return;}
        if(x.h>0)throw new ArithmeticException("split at zero");
        I w=x*rho;
        Pos(2*p.d.x+p.f.x*w);
        I s2=1/(2*(1-w)),s3=1/(3*(1-w));
        s2=new I(s2.l,S/2); s3=new I(s3.l,(S+2)/3);
        u=p.t.x*Sq(x)/(2*(1-w));
        h=p.J.x*u;
        F=((p.q.x-p.d.x)/(2*(1-w))+p.d.x*s3)*Sq(x)*x;
        L=(p.P.x+p.n.x*(1-p.d.x))*u-s2*Sq(x);
    }
    static I Near(Param p,I rho,I x,I y){
        I d=p.d.x,r=p.r.x,z=p.z.x,g=p.g.x,s=p.s.x;
        I q=p.q.x,n=p.n.x,J=p.J.x,D=p.D.x,C=p.C.x;
        I e=8*d/3,j=2*(1+s)/3,left=-d/(1+s);
        if(s.h<=S/16)left=Rat(-92,100); // Strong.cs handles [-1,-.92] separately
        Pieces(p,rho,x,out I ux,out I hx,out I fx,out I lx);
        Pieces(p,rho,y,out I uy,out I hy,out I fy,out I ly);
        I m=(x+y)/2,hd=J*d*(x-y),H2=(hx+hy)/2,Hd=hx-hy,H=J*d*m+rho*H2;
        I F3=(fx+fy)/2,F2=q*(Sq(x)+Sq(y))/4+rho*F3,L2=(lx+ly)/2;
        I cross=(1+d)*(p.t.x*(ux*y+uy*x)+2*rho*ux*uy);
        I K3=n*cross/2,K2=n*p.K.x*x*y/2+rho*K3;
        I J0=Sq(hd)/(8*D);
        I sx=R(D+rho*(J*d*x+rho*hx)),sy=R(D+rho*(J*d*y+rho*hy));
        I J2=Sq(hd+rho*Hd)/(2*Sq(sx+sy));
        I J3=(Hd*(2*hd+rho*Hd)/8+J0*(rho*J2/2-H))/(D+rho*H-Sq(rho)*J2/2);
        I B2=2*d*(F2-H2)-2*r*L2+n*((d*(z+Sq(g))+2*d*g)*x*y+rho*cross);
        I C1=-2*H+rho*(F2+K2+J2);
        I v=p.Y.x*m/C,w=rho*v;
        // j chosen so e+4*j*left=0. Convex remainder minimized at left.
        I curv=C+rho*C1+e*(left+2*w)+j*(Sq(left+w)+2*Sq(w));
        if(curv.l<=0||w.l<left.h)return -100;
        I B3=F3+K3-J3+v*B2+Sq(v)*C1+e*Sq(v)*v+j*rho*Sq(Sq(v));
        I grad=B2+2*v*C1+3*e*Sq(v)+4*j*rho*Sq(v)*v;
        I A=q-n*p.K.x-z*Sq(J)/D;
        I B=q+n*p.K.x-Sq(p.Y.x)/(2-D);
        I B0=At(Max(0,A.l))*Sq(x-y)/8+At(Max(0,B.l))*Sq(m)/2;
        I outp=B3-rho*Sq(grad)/(4*curv);
        return outp+B0/At(rho.h);
    }
    bool Direction(Param p,I rho,int x,I y,int depth){
        nearTests++;
        var b=Near(p,rho,x,y);
        if(b.l>0){
            minNear=Min(minNear,b.l);
            return true;
        }
        if(depth==0)return false;
        if(y.h-y.l>(1L<<(bits-6)) || (rho.h-rho.l)<S/256){
            long m=(y.l+y.h)/2;
            return Direction(p,rho,x,new I(y.l,m),depth-1)&&Direction(p,rho,x,new I(m,y.h),depth-1);
        }
        long mid=(rho.l+rho.h)/2;
        return Direction(p,new I(rho.l,mid),x,y,depth-1)&&Direction(p,new I(mid,rho.h),x,y,depth-1);
    }
    bool ContactCheck(Param p){
        if((2*p.d.x*mRadius-p.f.x*hRadius).h>0)throw new ArithmeticException("contact width");
        I rho=Unit*hRadius;
        return Direction(p,rho,-1,-Unit,14)&&Direction(p,rho,-1,Unit,14)
            &&Direction(p,rho,1,-Unit,14)&&Direction(p,rho,1,Unit,14);
    }

    static I H(Param p,I x,I y){
        return p.J.x*(p.t.x*y-p.f.x*x)/2+(p.q.x-1)*(x*y+x-y)/2;
    }
    I HEnd(Param p){
        I x=roof;
        I y=x+(Sq(tilt)-1)*(x-cut);
        return p.D.x+H(p,x,y);
    }
    static I GR(Param p){
        I g=p.g.x,d=p.d.x,r=p.r.x,z=p.z.x,W=p.W.x;
        return 1-r*((d.AtanhI()+(d/g).AtanhI())/d-(g+z)/W)
            -z*Sq((2*g+1+z)/W);
    }
    static I Lower(params I[] list){
        long t=long.MaxValue;
        foreach(I x in list)t=Min(t,x.l);
        return At(t);
    }
    I Valid(Param p){
        I d=p.d.x,r=p.r.x,z=p.z.x,g=p.g.x,W=p.W.x,t=p.t.x;
        I q=p.q.x,n=p.n.x,D=p.D.x,J=p.J.x,beta=n*W;
        I slope=J+(q-1)*(p.F0.x-1)/t;
        I H0=D+J*d*cut+(q-1)*Sq(cut)/2;
        U A=p.q-p.n*p.K-p.z*p.J*p.J/p.D;
        U B=p.q+p.n*p.K-p.Y*p.Y/(2-p.D);
        return Lower(q,1-q,n,1-beta,J,slope,D-J*(g-R(W)),2-D,roof-p.F0.x,
            Sq(g+q)-W-2*beta*(g+z)-Sq(beta)*r,HEnd(p),H0,A.a,B.a);
    }

    // Curvature bounds for a direction in (d,k). All derivatives are exact
    // interval jets, and scales depend only on endpoint positions.
    readonly struct Row {
        public readonly U h,F,L,plus,minus;
        public Row(U h0,U F0,U L0,U p,U m){
            h=h0;F=F0;L=L0;plus=p;minus=m;
        }
    }
    Row Jet(Param p,int i,I x){
        U d=p.d,q=p.q,n=p.n,t=p.t,f=p.f;
        if(i==1){
            // x is the middle coordinate in [0,1].
            U X=-2*d/f, u=1/(1-X*x), T=t*X*X*u/2;
            I y=Sq(X.x);
            U m=new U(y*new I(u.x.l,S)/2,u.x*X.x*X.a,
                u.x*X.x*X.b+Sq(u.x*X.a));  // N(xX)/x^2
            return new Row(p.J*(X*d+T*x),(q-d)*X*X*u/2+d*m,
                p.L*X+((p.P+n*(1-d))*T-m)*x,t*X*u,2*d);
        }
        bool low=i==2||i==4;
        I t2=Sq(tilt)-1,sc=Sq(tilt-1)-t2*cut/2;
        I inv=1/(1+x),R=low?1-inv:One;
        I w=i<3?Zero:1-cut/x,Y=R*(1+t2*w),sig=R*sc*w;
        // x/scale, y/scale and Sigma/scale. Avoid interval cancellation.
        U u0=d*R+t*t2*R*w/2,v0=p.g*R+t*t2*R*w/2;
        U h=p.J*u0+(q-1)*(x*Y-t2*R*w)/2;
        U inc=p.E*R+((p.P*t-1)*t2/2+sc)*R*w;
        U F=q*R*Y/2,L=inc+n*(v0-d*u0);
        U plus=t*Y,minus=-f*R;
        if(i>=3)F=F-d*sig*(low?inv:1/x);
        if(low){
            F=F+2*d*(p.A0*inv+inc)*inv;
            L=-2*(p.A0+n*d)*inv-L-2*n*d*u0;
            U o=plus;plus=minus-2*d*inv;minus=o+2*d*inv;
        }
        return new Row(h,F,L,plus,minus);
    }
    static I AbsMax(I x)=>At(Max(x.h,-x.l));
    static I MaxI(I x,I y)=>At(Max(x.h,y.h));
    I Top(Param p){
        I x=roof;
        I y=x+(Sq(tilt)-1)*(x-cut);
        // H <= J * U, as xy+x-y is nonnegative for x>=cut>=1.
        return p.D.x+p.J.x*(p.t.x*y-p.f.x*x)/2;
    }
    I Bottom(Param p,bool far) {
        I m=p.D.x-p.J.x*(p.g.x-R(p.W.x));
        I end=p.D.x+p.J.x*p.d.x*cut+(p.q.x-1)*Sq(cut)/2;
        return Pos(far?Lower(m,end,HEnd(p)):Lower(m,end));
    }
    readonly struct Bound {
        public readonly I yy,ww;
        public Bound(I y,I w){yy=At(y.h);ww=At(w.h);}
        public Bound MaxB(Bound v)=>new Bound(MaxI(yy,v.yy),MaxI(ww,v.ww));
        public static Bound operator *(Bound t,I x)=>new Bound(t.yy*x,t.ww*x);
        public static Bound operator +(Bound t,Bound v)=>new Bound(t.yy+v.yy,t.ww+v.ww);
        public override string ToString()=>string.Format(CultureInfo.InvariantCulture,"{0:F5}/{1:F5}",(double)yy.h/S,(double)ww.h/S);
    }
    Bound Curv(Param p,bool extra,int parts) {
        I h0=0,h2=0,F2=0,B=0;
        U plus=0,minus=0;
        bool init=false;
        for(int i=0;i<(extra?5:3);i++){
            I lo=i>=3?cut:Zero,hi=i>=3?roof:(i==1?One:cut);
            for(int k=0;k<parts;k++){
                var v=Jet(p,i,lo+(hi-lo)*Range(k,k+1,parts));
                h0=MaxI(h0,AbsMax(v.h.x));h2=MaxI(h2,AbsMax(v.h.b));
                F2=MaxI(F2,(1+p.d.x)*AbsMax(v.F.b)+2*AbsMax(p.d.a*v.F.a));
                B=MaxI(B,AbsMax((p.d*v.h+p.r*v.L).b)+AbsMax(v.h.b));
                if(init){
                    plus=new U(plus.x.Hull(v.plus.x),plus.a.Hull(v.plus.a),plus.b.Hull(v.plus.b));
                    minus=new U(minus.x.Hull(v.minus.x),minus.a.Hull(v.minus.a),minus.b.Hull(v.minus.b));
                } else {plus=v.plus;minus=v.minus;init=true;}
            }
        }
        U cl=p.n*(1+p.d)*plus*plus,cr=p.n*(1-p.d)*minus*minus;
        I comb=(AbsMax(cl.b)+AbsMax(cr.b))/2;
        I d2=AbsMax(p.D.b),m=Bottom(p,extra);
        I Z=d2*Sq(h0)/(4*Sq(m))+h0*h2/(2*m);
        return new Bound(F2+B/2+comb+Z,2*d2+B);
    }

    I Middle(Param p){
        I y=roof+(Sq(tilt)-1)*(roof-cut);
        return Sq(2*p.d.x)*p.W.x/(p.f.x*Sq(p.f.x))*
            (p.J.x*R(Top(p)/Bottom(p,true))/2+2*(1+p.d.x)*p.n.x*p.t.x*y);
    }

    // Endpoint polynomials in the bias coordinate. Scale is x for middle
    // and high, 1+x for low. Each tail is split at cut.
    readonly struct Edge {
        public readonly I h,F,L,u,v,yy,rt;
        public Edge(Param p,int kind,I x,I tilt,I cut){
            I d=p.d.x,g=p.g.x;
            I q=p.q.x,n=p.n.x;
            if(kind==1){
                I a=-2*d*x/p.f.x;
                I b=p.t.x*Sq(a)/(2*(1-a));
                u=d*a+b;v=g*a+b;
                h=p.J.x*u;
                I N=-(1-a).LogI()-a;
                F=(q-d)*Sq(a)/(2*(1-a))+d*N;
                L=p.L.x*a+(p.P.x+n*(1-d))*b-N;
                yy=Sq(x);
            } else {
                bool low=kind==2||kind==4;
                I w=kind>=3?x-cut:Zero;
                I y=x+(Sq(tilt)-1)*w;
                I sig=(Sq(tilt-1)-(Sq(tilt)-1)*cut/2)*w;
                u=(p.t.x*y-p.f.x*x)/2;
                v=(p.t.x*y+p.f.x*x)/2;
                h=H(p,x,y);
                I inc=p.P.x*v-(x+y)/2+sig;
                F=q*x*y/2-d*sig;
                L=inc+n*(v-d*u);
                yy=Sq(low?1+x:x);
                if(low){
                    F=F+2*d*(p.A0.x+inc);
                    L=-2*(p.A0.x+n*d)-L-2*n*d*u;
                    v=-2*d-v;
                }
            }
            rt=R(Pos(p.D.x+h));
        }
    }
    readonly struct Quartic {
        readonly long i,j,k,l,m;
        public Quartic(long a,long b,long c,long d,long e){i=a;j=b;k=c;l=d;m=e;}
        public Quartic(Param p,Edge x,Edge y,I left,Bound delta,int part){
            I d=p.d.x,r=p.r.x,n=p.n.x;
            I h=(x.h+y.h)/2,t=(x.F+y.F)/2,ll=(x.L+y.L)/2;
            I z=part==0?Sq(x.rt-y.rt)/2:Sq(x.h-y.h)/(2*Sq(x.rt+y.rt));
            I A=x.u*y.u+x.v*y.v,B=x.u*y.v+x.v*y.u;
            I F=t+n*(A+d*B)/2;
            I a=F-z-delta.yy*(x.yy+y.yy);
            I b=2*d*(t-h)-2*r*ll+n*(d*A+B);
            I c=p.C.x+F-2*h+z-delta.ww,e=8*d/3,f=2*(1+p.s.x)/3;
            if(part!=0){
                // On either side of zero bound each coefficient with the
                // correct sign before changing to the Bernstein basis.
                a=At(a.l);b=At(part==2?b.l:b.h);c=At(c.l);e=At(part==2?e.l:e.h);f=At(f.l);
            }
            I u=part==2?Zero:left,w=part==1? -u:1-u;
            I Q=a+u*(b+u*(c+u*(e+u*f)));
            I G=b+u*(2*c+u*(3*e+4*f*u));
            I R=part==1?a:a+b+c+e+f;
            i=Q.l;
            j=(Q+w*G/4).l;
            k=(Q+w*G/2+Sq(w)*(c+u*(3*e+6*f*u))/6).l;
            l=(R-w*(part==1?b:b+2*c+3*e+4*f)/4).l;
            m=R.l;
        }
        public bool Positive(long cost,int depth,ref long min){
            long f=Min(Min(i,m),Min(k,Min(j,l)));
            if(f>cost){
                min=Min(min,f-cost);
                return true;
            }
            if(i<=cost||m<=cost||depth==0)return false;
            long mid=(i+4*j+6*k+4*l+m)>>4;
            if(mid<=cost)return false;
            var a=new Quartic(i,(i+j)>>1,(i+2*j+k)>>2,(i+3*j+3*k+l)>>3,mid);
            if(!a.Positive(cost,depth-1,ref min))return false;
            var b=new Quartic(mid,(j+3*k+3*l+m)>>3,(k+2*l+m)>>2,(l+m)>>1,m);
            return b.Positive(cost,depth-1,ref min);
        }
    }

    // Grid for exact dyadic splits of decimal endpoint coordinates.
    const long Grid=10000L<<32;
    int kind1,kind2,part=0;  // 0 full, 1 negative, 2 positive
    I left,midBound;
    Bound delta;
    long pairs,nodes,leaves,small,minFar=long.MaxValue;
    int depthMax;
    Param param;
    Edge Pt(int kind,long X)=>new Edge(param,kind,Rat(X,Grid),tilt,cut);
    Quartic Poly(Edge a,Edge b){
        ++pairs;
        return new Quartic(param,a,b,left,delta,part);
    }
    long Cost(int kind,long length){
        I c=kind==1?midBound:(kind>=3?2*Sq(tilt):(I)2);
        return (c*Sq(Rat(length,Grid))/8).h;
    }
    void Rect(long a,long b,long c,long d,
        Edge x,Edge y,Edge u,Edge v,Quartic xu,Quartic xv,Quartic yu,Quartic yv,int depth){
        ++nodes;
        depthMax=Max(depthMax,depth);
        long q=Cost(kind1,b-a),w=Cost(kind2,d-c),z=q+w;
        long m=long.MaxValue;
        if(xu.Positive(z,20,ref m)&&xv.Positive(z,20,ref m)
                &&yu.Positive(z,20,ref m)&&yv.Positive(z,20,ref m)){
            minFar=Min(minFar,m);
            ++leaves;
            return;
        }
        if(depth==48)throw new ArithmeticException($"exterior {param.d.x} {param.g.x} {kind1} {kind2} {Rat(a,Grid)} {Rat(c,Grid)} {delta}");
        if(q>=w){
            long t=(a+b)/2;
            if(t<=a||t>=b)throw new ArithmeticException("grid");
            Edge p=Pt(kind1,t);
            Quartic pu=Poly(p,u),pv=Poly(p,v);
            Rect(a,t,c,d,x,p,u,v,xu,xv,pu,pv,depth+1);
            Rect(t,b,c,d,p,y,u,v,pu,pv,yu,yv,depth+1);
        } else{
            long t=(c+d)/2;
            if(t<=c||t>=d)throw new ArithmeticException("grid");
            Edge p=Pt(kind2,t);
            Quartic xp=Poly(x,p),yp=Poly(y,p);
            Rect(a,b,c,t,x,y,u,p,xu,xp,yu,yp,depth+1);
            Rect(a,b,t,d,x,y,p,v,xp,xv,yp,yv,depth+1);
        }
    }
    void Exterior(Param p,Bound normal,Bound far,int hr,int vr,int ct,int top){
        param=p;
        long k=(long)ct*Grid/100,t=(long)top*Grid/100;
        long[][] ranges={new long[]{0,hr*Grid/10000,k},new long[]{0,vr*Grid/10000,Grid},
            new long[]{0,k},new long[]{k,t},new long[]{k,t}};
        for(int i=0;i<5;i++)for(int j=i;j<5;j++){
            kind1=i;kind2=j;
            delta=j>=3?far:normal;
            var X=ranges[i];var Y=ranges[j];
            for(int q=1;q<X.Length;q++)for(int w=1;w<Y.Length;w++){
                if(i<2&&j<2&&q==1&&w==1){++small;continue;}
                long a=X[q-1],b=X[q],c=Y[w-1],d=Y[w];
                Edge x=Pt(i,a),y=Pt(i,b),u=Pt(j,c),v=Pt(j,d);
                Rect(a,b,c,d,x,y,u,v,Poly(x,u),Poly(x,v),Poly(y,u),Poly(y,v),0);
            }
        }
    }

    public const string Header="d0,d1,kmax,speed,cut,roof,dn,dstep,kstep,boxes,near_checks,near_min,regular_min,rapid_min,dYY,dWW,kYY,kWW,dYYtail,dWWtail,kYYtail,kWWtail,middle,sites,local,rectangles,leaves,polynomials,depth,bernstein_min";
    public static string Check(int D0,int D1,int total,int speed,int ct,int roof0,int slope,
        int dd,int dk,int step=500,int incr=4000,int hr=300,int vr=250){
        return new CountRange().Strip(D0,D1,total,speed,ct,roof0,slope,dd,dk,step,incr,hr,vr);
    }
    string Strip(int D0,int D1,int total,int speed,int ct,int roof0,int slope,
        int dd,int dk,int step,int incr,int hr,int vr){
        int d0=D0*1000,d1=D1*1000,top=total*1000;
        if(d0<=0||d1>=M||d0>=d1||step<=0||incr<=0||dd<=0||dk<=0||total<=0||
           speed<100||ct<100||roof0<=ct||hr<=0||hr>=ct*100||vr<=0||vr>=10000)
            throw new ArgumentException("invalid strip");
        rate=Rat(4,5);change=Rat(-slope,1000);cut=Rat(ct,100);roof=Rat(roof0,100);
        tilt=Rat(speed,100);hRadius=Rat(hr,10000);mRadius=Rat(vr,10000);
        long regular=long.MaxValue,boxes=0,rapid=long.MaxValue,sites=0;
        Bound cd=new Bound(0,0),ck=cd,fd=cd,fk=cd;
        midBound=0;
        for(int i=d0;i<d1;i+=step){
            I d=Range(i,Min(i+step,d1),M),mid=At((d.l+d.h)/2);
            var b=new ContactData(d,true);var c=new ContactData(mid,true);
            b=new ContactData(b,c,d-mid);
            var a=new ContactData(b);
            var bridge=new Param(a,Rat(top,M),rate,change);
            rapid=Min(rapid,Pos(GR(bridge)).l);
            for(int k=0;k<top;k+=incr){
                I w=Range(k,Min(k+incr,top),M),m=At((w.l+w.h)/2);
                var p0=new Param(a,new U(w,1,0),rate,change);
                var p=new Param(p0,new Param(a,new U(m,1,0),rate,change),w-m);
                var q=new Param(new Param(b,w,rate,change),new Param(c,w,rate,change),d-mid);
                regular=Min(regular,Pos(Valid(p)).l);
                if(!ContactCheck(p))throw new ArithmeticException($"local {i} {k}");
                cd=cd.MaxB(Curv(q,false,6));ck=ck.MaxB(Curv(p,false,6));
                fd=fd.MaxB(Curv(q,true,6));fk=fk.MaxB(Curv(p,true,6));
                midBound=MaxI(midBound,Middle(p));
                ++boxes;
            }
        }
        I costD=Sq(Rat(dd,M))/8,costK=Sq(Rat(dk,M))/8;
        Bound normal=cd*costD+ck*costK,far=fd*costD+fk*costK;
        // At a shared node use the leftmost permitted w in the two adjacent
        // cells. This harmless extra interval keeps w fixed in interpolation.
        for(int i=d0;;i=Min(d1,i+dd)){
            I d=Rat(i,M),dr=Rat(Min(i+dd,d1),M);
            left=At((-dr/(1+R(1-Sq(dr)))).l);
            var b=new ContactData(d,false);
            for(int k=0;;k=Min(k+dk,top)){
                Exterior(new Param(b,Rat(k,M),rate,change),normal,far,hr,vr,ct,roof0);
                ++sites;
                if(k==top)break;
            }
            if(i==d1)break;
        }
        if(boxes==0||sites==0||small!=3*sites||nodes!=2*leaves-27*sites||
            pairs!=nodes+81*sites||minFar<=0||minNear<=0)throw new Exception("incomplete run");
        return string.Join(",",new long[]{D0,D1,total,speed,ct,roof0,slope,dd,dk,boxes,
            nearTests,minNear,regular,rapid,cd.yy.h,cd.ww.h,ck.yy.h,ck.ww.h,fd.yy.h,fd.ww.h,
            fk.yy.h,fk.ww.h,midBound.h,sites,small,nodes,leaves,pairs,depthMax,minFar});
    }
}
