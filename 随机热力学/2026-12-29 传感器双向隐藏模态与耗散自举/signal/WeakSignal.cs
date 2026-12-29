// Continuous weak-contrast certificate using checked integer intervals.
// The grid and the mathematical bounds are documented alongside the code.
using System;
using System.Globalization;
using static System.Math;
using Wide = System.Int128;

public class WeakSignal {
    const int bits=44;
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
        public override string ToString()=>string.Format(CultureInfo.InvariantCulture,"[{0:G9},{1:G9}]",(double)l/S,(double)h/S);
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
        public U Sqrt(){
            I y=R(x),t=a/(2*y);
            return new U(y,t,(b-2*Sq(t))/(2*y));
        }
        public U Tight(U c,I span){
            return new U(x.Intersect(c.x+span*c.a+Sq(span)*b/2),a.Intersect(c.a+span*b),b);
        }
    }

    // L(x) = (atanh(sqrt(x))/sqrt(x)-1)/x and derivatives.
    static U Log3(U x){
        if(x.x.l<0||x.x.h>Rat(1,4).h)throw new Exception("series "+x.x);
        I y=x.x,f=Rat(1,59),a=0,b=0;
        for(int j=27;j>=0;--j) {
            b=b*y+2*a;
            a=a*y+f;
            f=f*y+Rat(1,2*j+3);
        }
        I err=new I(0,1);
        a+=err;
        return new U(f+err,a*x.a,a*x.b+(b+err)*Sq(x.a));
    }
    static I L3(I x) {
        if(x.l<0||x.h>Rat(1,4).h)throw new Exception("series "+x);
        I f=Rat(1,49);
        for(int j=22;j>=0;--j)f=f*x+Rat(1,2*j+3);
        return f+new I(0,1);
    }
    static U RootFunction(U z,U g){
        U W=g*g-z;
        U m=-1+(1-z)*(Log3(z)+Log3(z/(g*g))/(g*g*g)-1/(g*W));
        return (2+z*m)*m+4*(1+g)*(g+z)/(W*W);
    }
    static I Bisect(I z){
        long l=19*S/10,h=23*S/10;
        Pos(RootFunction(z,At(l)).x);
        Pos(-RootFunction(z,At(h)).x);
        for(int j=0;j<39;++j){
            long t=(l+h)/2;
            I v=RootFunction(z,At(t)).x;
            if(v.l>0) l=t;
            else if(v.h<0) h=t;
            else {
                long pad=16;
                while(pad<h-l) {
                    if(RootFunction(z,At(t-pad)).x.l>0&&RootFunction(z,At(t+pad)).x.h<0)
                        return new I(Max(l,t-pad),Min(h,t+pad));
                    pad*=2;
                }
                break;
            }
        }
        return new I(l,h);
    }
    static U Curve(I z,I g) {
        I nz=Pos(-RootFunction(z,new U(g,1,0)).a);
        I dot=RootFunction(new U(z,1,0),g).a/nz;
        I dd=RootFunction(new U(z,1,0),new U(g,dot,0)).b/nz;
        return new U(g,dot,dd);
    }
    static U Bracket(I z) {
        I c=At((z.l+z.h)/2),span=z-c;
        I g=Bisect(c);
        U b=Curve(c,g);
        U a=Curve(z,g+span*2);
        Pos(a.a);Pos(2-a.a);
        a=a.Tight(b,span);
        return Curve(z,a.x).Tight(b,span);
    }
    static U Square(U x)=>new U(Sq(x.x),2*x.a*x.x,2*(x.x*x.b+Sq(x.a)));
    static U Var(I x,bool active)=>new U(x,active?1:0,0);
    class Param {
        public U z,r,s,h,g,W,w,q,Q,beta,n,P,E,J,gam,H,D,c,A,L,M,C1,pz,base0,delta0,F00,rr;
        public Param(I zz,U root,I shift,bool alongZ,bool alongK){
            z=Var(zz,alongZ);r=1-z;s=r.Sqrt();h=1/(1+s);
            U G=alongZ?root:root.x;
            U W0=Square(G)-z;
            U m=1+z*(-1+r*(Log3(z)+Log3(z/Square(G))/(G*G*G)-1/(G*W0)));
            U v=2*(G+z)/(W0*(1+m));
            U Z=G*G+2*G+z+2*G*r*v-z*r*Square(v);
            q=(G*G+z+2*G*z+z*r*v*(v+2))/Z;
            Q=2*(1+v)*(1+G+r*v)/Z;
            beta=q-z*Q;gam=1-q;
            g=G+Var(shift,alongK);
            W=Square(g)-z;w=W.Sqrt();
            n=beta/W;
            P=(g+q)/W; E=(g*q+z)/W;
            J=P+E+n*r;
            H=J/gam;
            U V=Log3(z)+Log3(z/Square(g))/(g*g*g)-(Q+1/g)/W;
            C1=1-2*n-r*V;
            c=2*n+z*C1;
            D=2-c;
            M=P+n*(1-g);
            U el=(1+g*Q)/W-n+M;
            A=2*g*n+z*(el-M);
            L=A+z*M;
            pz=Q+2*g*n+(2*g*n*(g*C1-2*el)-z*el*el)/c;
            base0=Q-2*n*(1+g)-J*J/D;
            U t=1/(g+w);
            F00=h*h-s*h*V-t*((P+Q-n)/g-n+h*(P+n))-n*z*h*(h*h+t*t)/2;
            rr=1-r*(Log3(z)+Log3(z/Square(g))/(g*g*g)-1/(g*W)-1/W)-Square((1+2*g+z)/W);
            delta0=Q-2*n-J*J/D-h*(1-n*(g*g+z));
        }
        public (U df,U left,U right) Inner(I t) {
            U u=new U(z.x*t,1,0), C=D+u*J, Lm=L+r*n*u;
            I disc=Pos(Sq(2-C.x)+4*u.x*Lm.x);
            I gap=R(disc),val=2*Lm.x/(2-C.x+gap);
            // Only V and its first derivative with respect to u enter df.a.
            U V=new U(val,(r.x*n.x+J.x*val-Sq(val))/gap,0);
            U a=2*n+(-M+2*n*u)*V, b=M-2*g*n-2*n*u;
            U d=(r*n+J*V-Square(V))/c;
            U df=z*((a+b)*(a-b)+2*A*(-M*d+2*n*V+2*n))+Square(A+u*a)
                    +2*g*(2*A+u*a)*a-(2*V+u*Square(V))*(2*A+u*b)*b-A*A*(2*d+Square(V));
            return (df,A+u*a,A+u*b);
        }
    }

    long diagI,diagO,count,baseChecks;
    I z,r,s,h,g,W,w,q,Q,beta,n,P,E,J,gam,H,D,c,A,L,M,C1,k,nt,base0,delta0;
    void Assign(Param a) {
        z=a.z.x;r=a.r.x;s=a.s.x;h=a.h.x;g=a.g.x;
        W=a.W.x;w=a.w.x;q=a.q.x;Q=a.Q.x;beta=a.beta.x;n=a.n.x;
        P=a.P.x;E=a.E.x;J=a.J.x;gam=a.gam.x;H=a.H.x;
        D=a.D.x;c=a.c.x;A=a.A.x;L=a.L.x;M=a.M.x;C1=a.C1.x;
        k=n*(Sq(g)+z);nt=2*g*n;
        base0=new I(Max(0,a.base0.x.l),a.base0.x.h);
        delta0=a.delta0.x;
    }
    static I First(I x)=>new I(x.l,(x.l+x.h)/2);
    static I Last(I x)=>new I((x.l+x.h)/2,x.h);
    static I NonNeg(I x)=>new I(Max(0,x.l),Max(0,x.h));
    static I Negative(I x)=>-NonNeg(-x);
    static void Require(bool ok,string msg){if(!ok)throw new Exception(msg);}
    bool Inner(I t,int depth,Param a) {
        ++diagI;
        bool ok=false;
        try {
            var p=a.Inner(t);
            ok=p.df.a.h<0&&p.left.x.l>0&&p.right.x.l>0;
        } catch(ArithmeticException) {}
        if(ok)return true;
        if(depth<=0)return false;
        return Inner(First(t),depth-1,a)&&Inner(Last(t),depth-1,a);
    }
    bool Outer(I t,int depth) {
        ++diagO;
        I u=z*t,b=-nt,y=nt*g;
        I j=J-gam*t/2,f=(q-z+r*k)/2;
        I gap0=c-u*j;
        I top=gap0+R(Sq(gap0)+4*u*(L+t*f));
        if(top.l<S/16){
            if(depth<=0)return false;
            return Outer(First(t),depth-1)&&Outer(Last(t),depth-1);
        }
        I V=2*(L+t*f)/top;
        I v=u*V, de=(f+v*(j-V))/c;
        I e=(1+g*Q)/W-n, a1=Q+V*((1+k)*t-M),a=y+z*a1;
        I F=(a+y)*a1-z*Sq(b)+(Sq(y)*C1-(A+nt)*e*y-Sq(A)*(Q-1-k+2*V*(j-V)))/c;
        I gap=F+2*A*((1+k)*V-M*de)-(2*A+u*b)*b*(2+v)*V-Sq(A*V);
        if(gap.l>0 && a.l>0 && (A+u*b).l>0)return true;
        if(depth<=0)return false;
        return Outer(First(t),depth-1)&&Outer(Last(t),depth-1);
    }
    bool Basic(I shift,U root,I zz) {
        ++baseChecks;
        var a=new Param(zz,root,shift,false,true);
        if(a.base0.a.l<=0||a.delta0.x.l<=0||a.pz.a.l<=0||a.F00.a.l<=0)return false;
        a=new Param(zz,root,shift,false,false);
        Assign(a);
        if(q.l<=0||gam.l<=0||beta.l<=0||beta.h>=S||J.l<=0||c.l<=0||A.l<=0||L.l<=0||M.l<=0||
           (D-z*J/(g+w)).l<=0||(q-z).l<=0||(1-k-nt).l<=0)return false;
        if((1-z*H).l<=0||(D-z*J/(g+w)-1).l<=0)return false;
        if(!Inner(-Unit/(g+w),8,a))return false;
        if(!Outer(Unit*H,8))return false;
        if(!PairCheck())return false;
        return true;
    }
    static I Kmax=Rat(3,5);
    void Grid(I zz,U root,I shift,int dep) {
        if(Basic(shift,root,zz)) {count++;return;}
        if(dep==0) throw new Exception("base "+zz+" "+shift);
        if((shift.h-shift.l)>8*(zz.h-zz.l)) {
            Grid(zz,root,First(shift),dep-1);Grid(zz,root,Last(shift),dep-1);
        } else {
            var l=First(zz);var h=Last(zz);
            Grid(l,Bracket(l),shift,dep-1);Grid(h,Bracket(h),shift,dep-1);
        }
    }
    static string Core(int start,int stop,int step) {
        WeakSignal a=new WeakSignal();
        for(int i=start;i<stop;i+=step) {
            I z=Range(i,Min(stop,i+step),10000);
            U root=Bracket(z);
            Pos(new Param(z,root,Zero,true,false).F00.a);
            Pos(new Param(z,root,Kmax,false,false).rr.x);
            a.Grid(z,root,new I(0,Kmax.h),18);
        }
        Require(a.pairs==a.count,"pair count");
        return string.Join(",",start,stop,step,a.baseChecks,a.count,a.diagI,a.diagO,a.oppN,a.mixN);
    }

    long oppN,mixN,pairs;
    bool Opposite(I t,int depth) {
        ++oppN;
        I lm=2/(2+g*t), slope=1-beta-(1+z*n+g*(P+n))*lm;
        I low=Q+(P-n*g-n)*lm-h*NonNeg(slope);
        if(slope.l<0){
            I ab=NonNeg(H*(t-H));
            I mass=NonNeg((E+z*P)*t/2+(q-z)*(Sq(t)-2*ab)/4-r*n*(2+g*t+W*ab)/2);
            I gap=c-z*t*(J-gam*t/4)/2;
            I den=gap+R(Sq(gap)+4*z*mass);
            if(den.l>S/32) low+=Negative(slope)*2*mass/den;
            else low=-1;
        }
        if(low.l>0)return true;
        if(depth<=0)return false;
        return Opposite(First(t),depth-1)&&Opposite(Last(t),depth-1);
    }
    bool MixCheck(I t,I l) {
        I o=1-t;
        if((t*l).l>2*S||(o*l).l>(H*g).h)return true;
        I a=(o*l/g).Intersect(new I(0,H.h));
        I y=(1-t*l).Intersect(new I(-S,S));
        I wy=R(W+z*Sq(y)),al=(1+y)/(wy+g),b=(Sq(y)-1)/(wy+g);
        I vy=y/wy,vv=(1-z*al*vy)/g;
        I aa=(g-z*al)/(g*(wy+g)),bb=aa/g+al*vv,cc=aa/g-z*Sq(al)/(g*wy);
        I F=t*(t*((E/g-z*n/g)*bb+n*(1/g+1)*aa+(cc+z*n*bb)/g)+o*n*(1+1/g)*vv);
        I e1=J/g,ph=e1/D,j=J-gam*a/2;
        I V1=Sq(t)*aa*J+gam*Sq(o/g)/2;
        I r0=R(D),rx=R(D+z*a*j),ry=R(D+z*b*J);
        I dx=z*o/g*j/(rx+r0),dy=-z*t*al*J/(ry+r0);
        I V2=((e1*dx/r0+gam*o/Sq(g))/rx+(e1*dy/r0+J*t*vv)/ry+ph*(dx+dy))/(rx+ry);
        I dh=o*j/g+t*J*al;
        I pen=V1*ph+dh*V2;
        if(pen.l<=0)return false;
        I ni=-(P+n)*vv-n-z*n/g*al-al*((1+z*n*y)/(g*wy)+n);
        I no=1/Sq(g)-n-z*n/g*vy-n*(1/g+vy);
        I N=t*ni+o*no;
        I mass=(E+z*P)*(o/g-t*al)/2+(q-z)*a*o/(4*g)
              +r*n*(z*b*o/g+o*y-t)/2-z*l*Sq(dh/(rx+ry))/2;
        I gap=c-z*(a*j+b*J)/2;
        if(gap.l<=0)return false;
        I target=F+pen;
        I correction=Negative(N)*NonNeg(mass)+2*NonNeg(N)*Negative(mass);
        // Either divide by a positive lower bound on the gap, or use
        // the positive part of the quadratic root for a tighter estimate.
        if((target*gap+correction).l>0)return true;
        I disc=Sq(gap)+4*z*l*NonNeg(mass);
        I term=2*Negative(N)*NonNeg(mass)/(gap+R(disc))+2*NonNeg(N)*Negative(mass)/gap;
        return (target+term).l>0;
    }
    bool Mixed(I t,I l,int depth) {
        ++mixN;
        if(MixCheck(t,l))return true;
        if(depth<=0)return false;
        if(12*(t.h-t.l)>=l.h-l.l)
            return Mixed(First(t),l,depth-1)&&Mixed(Last(t),l,depth-1);
        return Mixed(t,First(l),depth-1)&&Mixed(t,Last(l),depth-1);
    }
    bool PairCheck() {
        I minC=D-z*J/(g+w);
        if((minC*W-z*J*g).l<=0||(W-3*z).l<=0||
           (3*W*w*(g+w)-4*Sq(Sq(g))).l<=0||(w*(g+w)-Sq(g)).l<=0||
           ((P-g*n)*W-q).l<=0||(D-z*J/(g+w)-z*J*g/W).l<=0||
           (c-z*J*H/2).l<=0||(s-gam).l<=0||(h-q/Sq(g)).l<=0||
           (E-z*n*(1+1/(g+w))).l<=0||
           (q-z-z*Sq(J)/(2*D)).l<=0||(E-z*n).l<=0||(P-g*n).l<=0||
           (P-1/w).l<=0)return false;
        if(!Opposite(2*H*Unit,8))return false;
        if(!Mixed(Unit,Unit*(g*H+2),15))return false;
        ++pairs;
        return true;
    }

    long mixedTailX,mixedTailY,tailChecks,tailPairs;
    I R0,B,G,K,Cp,jp,p1,f,lg;
    bool TailSetup(){
        ++tailChecks;
        R0=1+g*H;B=1+g+W*H;G=R0*w;K=R0*(R0-2);
        jp=J*H/2;Cp=D+z*jp; f=(1+g*Q)/W;
        p1=(Sq(gam)+Q*(2*(g+q*r+z)-Q*z*r))/(gam*W);
        if(p1.l<=0||K.l<=0||R0.l<=0||jp.l<=0||
           (p1-n*(H+1/(g+w))).l<=0)return false;
        I u=f+n+z*p1/(g+w), v=p1*w/R0-2*n;
        I a=nt+z*u, b=2*n*W+z*p1*w/R0;
        I T2=(C1-2*h+2*n*h-jp)/s-((2*nt+z*u)*u-2*n*v)/b;
        I Y=R0*b/(g*a);
        if(a.l<=0||Y.l<3*S||(T2+2*Sq(Y)/(3*(1+R(1+z*Sq(Y))))).l<=0)return false;
        lg=L3(z/Sq(g))/(g*Sq(g));
        return true;
    }
    bool TailX(int side,I X,int depth) {
        ++mixedTailX;
        I T,V,j,j1,b1,ac,tac;
        if(side==0){
            I wx=R(W+z*Sq(X));
            T=(Sq(X)-1)/(wx+g);V=X/wx;
            j=J*T;j1=J*V;b1=P*V;
            ac=T/(g*wx);
            tac=X*ac-V*Sq(V)*L3(z*Sq(V));
        } else {
            T=(side*X-1)/g;V=side/g;
            j=T*(J-gam*T/2);j1=V*(J-gam*T);b1=V*(P-T);
            ac=0;tac=-side*lg;
        }
        I C=D+z*j;
        I a1=p1+n*(T-H),a=n*g*R0+z*a1,b=n*X;
        I den=Sq(a)-z*Sq(b);
        if(den.l>0 && (z*Sq(b/a)).h<=S/4){
            I rt=R(den),e1=f-n*g*T, e2=e1+a/(g+w)+w*Sq(b)/(a+rt);
            I dx=w/R0*(a1+n*R0/(g+w)-Sq(b)/(a+rt))-n;
            I lt=n*((R0*e1-2*a1)/a+H)-f/g;
            I O=X*lt-tac+K*(b/a)*Sq(b/a)*L3(z*Sq(b/a))+(K+1)*lg;
            I T0=2*(C1-2*h+2*n*h-(j+jp)/2+z*Sq(j-jp)/(2*Sq(R(C)+R(Cp))))/s;
            I P0=T0-((2*nt+z*e2)*e2-4*n*dx)/(w*rt/R0);
            I den0=nt+z*(e1-b);
            if(den0.l>0&&(P0+12/(1+R(1+9*z))+Negative(O)/3).l>0) {
                I L0=(Q-n)*X/Sq(g)+(P/g-n)*V-(side==0?q/Sq(g)*T*V:Zero);
                I L1=j1*(h+(jp-j)/(C+R(C*Cp)))/s;
                I L2=n*(H*V+X*a1/a);
                I L3c=lt-ac+n*K*b*(b-a*V)/(a*den);
                I Z0=L0+L1+L2,Z1=b1+n*B*V,Z2=n*(V*a-b);
                I need=NonNeg(a+g*b);
                if(TailY(3*Unit,6,den0,need,Z0,Z1,Z2,L3c,a,b,den))return true;
            }
        }
        if(depth<=0)return false;
        return TailX(side,First(X),depth-1)&&TailX(side,Last(X),depth-1);
    }
    bool TailY(I Y,int depth,I den0,I need,I Z0,I Z1,I Z2,I L3c,I a,I b,I den){
        ++mixedTailY;
        I Z=R(1+z*Sq(Y));
        if((den0*Y-need*Z).h<0)return true;
        I root=R(Sq(G)*den+Sq(K)*z*Sq(Y));
        I diff=(Sq(K*Y*a)-Sq(R0)*den*(Sq(a)-Sq(g*b)))/(a*den*(a*root+R0*g*den));
        if((Z0-Z1*Sq(Y)/(1+Z)+Z2*diff+L3c*Y).h<0)return true;
        if(depth<=0)return false;
        return TailY(First(Y),depth-1,den0,need,Z0,Z1,Z2,L3c,a,b,den)
            && TailY(Last(Y),depth-1,den0,need,Z0,Z1,Z2,L3c,a,b,den);
    }
    bool CheckTail(I zz,U root,I shift){
        var p=new Param(zz,root,shift,false,false);
        if(p.gam.x.l<=0||p.beta.x.l<=0||p.q.x.l<=0||p.J.x.l<=0||
           shift.h-shift.l>S/25)return false;
        Assign(p);
        if(!TailSetup())return false;
        I outer=new I(S,R0.h);
        return TailX(0,new I(-S,S),10)&&TailX(-1,-outer,10)&&TailX(1,outer,10);
    }
    void TGrid(I zz,U root,I shift,int dep) {
        if(CheckTail(zz,root,shift)) {tailPairs++;return;}
        if(dep==0) throw new Exception("tail "+zz+" "+shift);
        if((shift.h-shift.l)>8*(zz.h-zz.l)){
            TGrid(zz,root,First(shift),dep-1);TGrid(zz,root,Last(shift),dep-1);
        } else {
            var l=First(zz);var h=Last(zz);
            TGrid(l,Bracket(l),shift,dep-1);TGrid(h,Bracket(h),shift,dep-1);
        }
    }
    static string Tails(int start,int stop,int step) {
        WeakSignal a=new WeakSignal();
        for(int i=start;i<stop;i+=step) {
            I z=Range(i,Min(stop,i+step),10000);
            U root=Bracket(z);
            a.TGrid(z,root,new I(0,Kmax.h),22);
        }
        return string.Join(",",a.tailChecks,a.tailPairs,a.mixedTailX,a.mixedTailY);
    }

    public const string Header="z_start_1e4,z_end_1e4,z_step_1e4,core_attempts,core_boxes,inner_visits,linear_visits,opposite_visits,cross_visits,tail_attempts,tail_boxes,X_visits,Y_visits";
    public static string Check(int strip,int step) {
        Require(strip>=0&&strip<8&&(step==4||step==5),"grid");
        int a=strip*200,b=a+200;
        return Core(a,b,step)+","+Tails(a,b,step);
    }
}
