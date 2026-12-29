// Single-threaded integer verification for the exterior of the contact boxes.
// Every endpoint is an integer in units 2^-54. No transcendental library bound.
using System;
using static System.Math;
using Wide = System.Int128;

public class DualWaiting {
    const int bits=54;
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
    static long LogLow(long x) {
        if(x<S) throw new Exception("log argument below 1");
        long carry=0;
        while (x>2*S) {x>>=1; carry+=l2;}
        return carry+LogUnit(x);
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
            return new I(Div(x.l,x.l<0?y.l:y.h),-Div(-x.h,x.h<0?y.h:y.l));
        }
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
        public I AtanhI()=>((1+this)/(1-this)).LogI()/2;
    }

    static readonly I d=I.Rat(3,5),s=I.Rat(4,5),r=I.Rat(16,25);
    // Integer coordinate ticks in multiples of 1/(20*2^40).
    const long T=20L<<40, a=8L<<40,b=32L<<40;
    I g,h,W,J,P,E,R,L,N,mu,nu,eps,gamma,ps;
    long local,divisor,divmax,hadd,uadd,vsub;
    long count,checkedCorners,inside,leaves,worst=long.MaxValue;
    int depth;
    readonly struct Coord {
        public readonly I v,A,B,H,da,db;
        public Coord(I v,I A,I B,I H) {
            this.v=v;this.A=A;this.B=B;this.H=H;
            da=(v-(1-d))*(v-(1-d));db=(v-(1+d))*(v-(1+d));
        }
    }
    sealed class Segment {
        public long l,u;
        public Coord x,y;
        public Segment left,right;
        public Segment(long l,long u,DualWaiting p) {
            this.l=l;this.u=u;
            x=p.Corner(l,l,u);y=p.Corner(u,l,u);
        }
        public void Split(DualWaiting p) {
            if(left!=null)return;
            if(((u-l)&1)!=0||l>=u)throw new Exception("tick exhaustion");
            long m=(u+l)/2;
            left=new Segment(l,m,p);right=new Segment(m,u,p);
        }
    }
    Coord Corner(long V,long l,long u) {
        I v=I.Rat(V,T),m=I.Rat(Min(b,Max(a,V)),T), delta=(v-m)/(h-m);
        I z=h-m, oo=W/z;
        I w=(z+oo)/2-g+d*delta.AbsI();
        I A=-P*(z-oo)/2+(z*z/W).LogI()/2+E*delta;
        I B=R/r-d*d/r+P*w-delta*delta/2;
        I H=R+J*w;
        I delta2=I.Rat(u-l,2*T);
        if (l>=a && u<=b) {
            I zm=h-I.Rat(u+l,2*T);
            H-=J*W*delta2*delta2/(2*z*zm*zm);
        } else {
            if(l<b && u>a) throw new Exception("straddling breakpoint");
            B+=delta2*delta2/(2*z*z);
        }
        return new Coord(v,A,B,H);
    }

    readonly struct Node {
        public readonly long c,g,q;
        public readonly I x,y;
        public Node(long c,long g,long q,I x,I y) {
            this.c=c;this.g=g;this.q=q;this.x=x;this.y=y;
        }
    }
    Node Combine(Coord x,Coord y){
        I weightedH=nu*x.da+nu*y.db,weightedB=mu*x.da+mu*y.db;
        return new Node((x.H+y.H+L*(x.v*y.v+r)-N*r*(x.v+y.v)-4*gamma-weightedH).l,
               (weightedB+x.B+y.B+L*(x.v+y.v)).h,(y.A-x.A+L*(x.v-y.v)).h,x.v,y.v);
    }
    long Check(Node i,Node j) {
        ++checkedCorners;
        long c=Min(i.c,j.c);
        if (c<=0)return -S;
        I xp=i.x*j.x,yp=i.y*j.y;
        long H=Div(Root(Dn(i.c>>1,j.c>>1))*5/4+hadd,divmax);
        long ut=((i.g+j.g-(N*xp+N*yp+2*r*N).l+4*uadd+3)>>2);
        long U=-Div(-ut,ut>=0?divisor:divmax);
        long V=Max(0,-Div(-((i.q+j.q-(N*xp-N*yp).l-4*vsub+3)>>2),divisor));
        if (U+V<0) return -(U+V);
        long q=H-U;
        if(q<=0)return -S;
        // Equivalent bound at H (lower), U (upper) and V (upper).
        // M = H/2 + sqrt((H/2-1)^2+q). Evaluate both roots outward.
        long k=(H>>1)-S,k1=k+1;
        long t=k+Root(Max(0,Min(Dn(k,k),Dn(k1,k1))-1)+q);
        long t1=k1+1+Root(Max(Up(k,k),Up(k1,k1))+q);
        if(t<=0)return -S;
        long m=Root(Dn(t,2*S+t)), upper=Root(Up(t1,2*S+t1))+1;
        long v=S+t-H;
        long margin=LogLow(m+S+t)+Dn(v,(v<0?upper:m))-V;
        return Min(margin,Min(c,q));
    }

    long Dmax(Segment v,long x) {return Max(Abs(v.l-x),Abs(v.u-x));}
    void Recurse(Segment x,Segment y,Segment z,Segment w,int k){
        count++;
        if(k>130||count>30000000) throw new Exception($"unresolved tree {x.l/(double)T} {y.l/(double)T} {z.l/(double)T} {w.l/(double)T}");
        long rad=Max(Max(Dmax(x,a),Dmax(y,b)),Max(Dmax(z,a),Dmax(w,b)));
        if(rad<=local){inside++;return;}
        Node i0=Combine(x.x,y.x),i1=Combine(x.y,y.x),i2=Combine(x.x,y.y),i3=Combine(x.y,y.y);
        Node j0=Combine(z.x,w.x),j1=Combine(z.y,w.x),j2=Combine(z.x,w.y),j3=Combine(z.y,w.y);
        long margin=long.MaxValue;
        for(int i=0;i<4 && margin>40;i++){
            Node n=(i==0?i0:i==1?i1:i==2?i2:i3);
            for(int j=0;j<4 && margin>40;j++)
                margin=Min(margin,Check(n,j==0?j0:j==1?j1:j==2?j2:j3));
        }
        if (margin>40){
            ++leaves;
            depth=Max(k,depth);
            worst=Min(worst,margin);
            return;
        }
        long dx=x.u-x.l,dy=y.u-y.l,dz=z.u-z.l,dw=w.u-w.l;
        long width=Max(Max(dx,dy),Max(dz,dw));
        if(width==dx){
            x.Split(this);Recurse(x.left,y,z,w,k+1);Recurse(x.right,y,z,w,k+1);
        }else if(width==dy){
            y.Split(this);Recurse(x,y.left,z,w,k+1);Recurse(x,y.right,z,w,k+1);
        }else if(width==dz){
            z.Split(this);Recurse(x,y,z.left,w,k+1);Recurse(x,y,z.right,w,k+1);
        }else{
            w.Split(this);Recurse(x,y,z,w.left,k+1);Recurse(x,y,z,w.right,k+1);
        }
    }
    public string Run(int G,int l,int n,int box,int delta) {
        if (count!=0) throw new Exception("create a new instance per endpoint");
        g=I.Rat(G,1000);L=I.Rat(l,10000);N=I.Rat(n,10000);
        local=checked((long)((Wide)box*T/1000000));
        I step=I.Rat(delta*delta,8000000);
        mu=step;nu=step*I.Rat(11,10);eps=I.Rat(5,4)*step;gamma=step*I.Rat(6,25);
        ps=d.AtanhI()+d/r;
        divisor=(1-eps).l;divmax=(1-eps).h;
        hadd=(2*gamma/s).l;uadd=(eps*d*d/r).h;vsub=(eps*ps).l;
        h=g+1;W=g*g-d*d;J=(2*g+1+d*d)/W;
        P=h/W;E=g*P-1;
        R=1+r*((d.AtanhI()+(d/g).AtanhI())/d-P);
        var mesh=new long[]{-20*T,a,b,31*T/4};
        Segment[] v=new Segment[3];
        for(int i=0;i<3;i++) v[i]=new Segment(mesh[i],mesh[i+1],this);
        for(int i=0;i<3;i++) for(int j=0;j<3;j++)
          for(int u=0;u<3;u++) for(int z=0;z<3;z++){
            if(3*i+j>3*u+z)continue;
            Recurse(v[i],v[j],v[u],v[z],0);
          }
        if(count!=2*(leaves+inside)-45 || inside==0 || worst<=40)
           throw new Exception("tree count");
        return $"{G},{l},{n},{box},{delta},{count},{leaves},{inside},{checkedCorners},{worst},{depth}";
    }
}
