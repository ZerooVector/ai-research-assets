// Exploratory coverage counts. Does not certify the local neighborhoods.
using System;
using System.Collections.Generic;
using static System.Math;

public class PairCoverage {
    const double d=0.6, s=0.8, r=0.64, a=0.4, b=1.6;
    double g,h,W,J,P,E,R,xx,yy,L,N,local;
    long count,checkedCorners,inside,unresolved;
    long[] depths=new long[100];
    double worst=1.0;
    string loc="";
    struct Coord {
        public double v,A,B,H;
    }
    struct Segment {
        public double l,u;
        public Coord x,y;
        public Segment(double l,double u,PairCoverage p) {
            this.l=l;this.u=u;
            x=p.Corner(l,l,u);y=p.Corner(u,l,u);
        }
    }
    Coord Corner(double v,double l,double u){
        double m=Min(b,Max(a,v)), delta=(v-m)/(h-m);
        double z=h-m, oo=W/z;
        double w=(z+oo)*.5-g+d*Abs(delta);
        double A=-P*(z-oo)*.5+Log(z*z/W)*.5+E*delta;
        double B=R/r-d*d/r+P*w-.5*delta*delta;
        double H=R+J*w;
        if (l>=a && u<=b) {
            double zm=h-.5*(u+l);
            H-=.5*J*W*(v-.5*(u+l))*(v-.5*(u+l))/(z*zm*zm);
        } else B+=(u-l)*(u-l)/(8*z*z);
        return new Coord{v=v,A=A,B=B,H=H};
    }
    struct Node {
        public double c,g,q,x,y;
    }
    Node Combine(Coord x,Coord y) {
        return new Node{c=x.H+y.H+L*(x.v*y.v+r)-N*r*(x.v+y.v),
            g=x.B+y.B+L*(x.v+y.v),q=y.A-x.A+L*(x.v-y.v),x=x.v,y=y.v};
    }
    double Check(Node i,Node j) {
        ++checkedCorners;
        double xp=i.x*j.y,yp=i.y*j.x;
        if (Min(i.c,j.c)<0.5) return -10;
        double H=Sqrt(i.c*j.c)/(2*s);
        double U=(i.g+j.g-N*(xp+yp+2*r))*.25;
        double V=Abs(i.q-j.q-N*(xp-yp))*.25;
        double q=H-U;
        if(q<=0)return q;
        double k=.5*H-1;
        double t=k+Sqrt(k*k+q);
        double m=Sqrt(t*(2+t));
        return Asinh(m)+m*(1+t-H)-V;
    }
    double Dmax(Segment v,double x) {return Max(Abs(v.l-x),Abs(v.u-x));}
    double Radius(Segment x,Segment y,Segment z,Segment w) {
        return Max(Max(Dmax(x,a),Dmax(y,b)),Max(Dmax(z,b),Dmax(w,a)));
    }
    void Recurse(Segment x,Segment y,Segment z,Segment w,int k){
        count++;
        if(count>20000000)throw new Exception("large tree");
        double rad=Min(Radius(x,y,z,w),Radius(y,x,w,z));
        if(rad<=local){inside++;return;}
        Node i0=Combine(x.x,y.x),i1=Combine(x.y,y.x),i2=Combine(x.x,y.y),i3=Combine(x.y,y.y);
        Node j0=Combine(z.x,w.x),j1=Combine(z.y,w.x),j2=Combine(z.x,w.y),j3=Combine(z.y,w.y);
        double margin=double.PositiveInfinity;
        for(int i=0;i<4 && margin>1e-11;i++){
            Node n=(i==0?i0:i==1?i1:i==2?i2:i3);
            for(int j=0;j<4 && margin>1e-11;j++)
                margin=Min(margin,Check(n,j==0?j0:j==1?j1:j==2?j2:j3));
        }
        if (margin>1e-11){
            depths[k]++;
            if (margin<worst)worst=margin;
            return;
        }
        double dx=x.u-x.l,dy=y.u-y.l,dz=z.u-z.l,dw=w.u-w.l;
        double width=Max(Max(dx,dy),Max(dz,dw));
        if(width<0.000001||k>84) {
            if(unresolved++==0)loc=$"{x.l} {y.l} {z.l} {w.l} {margin}";
            if (unresolved>10000) throw new Exception(loc);
            return;
        }
        double m;
        if(width==dx){
            m=(x.u+x.l)/2;
            Recurse(new Segment(x.l,m,this),y,z,w,k+1);Recurse(new Segment(m,x.u,this),y,z,w,k+1);
        }else if(width==dy){
            m=(y.u+y.l)/2;
            Recurse(x,new Segment(y.l,m,this),z,w,k+1);Recurse(x,new Segment(m,y.u,this),z,w,k+1);
        }else if(width==dz){
            m=(z.u+z.l)/2;
            Recurse(x,y,new Segment(z.l,m,this),w,k+1);Recurse(x,y,new Segment(m,z.u,this),w,k+1);
        }else{
            m=(w.u+w.l)/2;
            Recurse(x,y,z,new Segment(w.l,m,this),k+1);Recurse(x,y,z,new Segment(m,w.u,this),k+1);
        }
    }
    public string Run(double G,double l,double n,double box) {
        g=G;L=l;N=n;local=box;
        h=g+1;W=g*g-d*d;J=(2*g+1+d*d)/W;
        P=h/W;E=g*P-1;xx=Atanh(d);yy=Atanh(d/g);
        R=1+r*((xx+yy)/d-P);
        var t=System.Diagnostics.Stopwatch.StartNew();
        var mesh=new double[]{-20,a,b,2*h};
        Segment[] v=new Segment[3];
        for(int i=0;i<3;i++) v[i]=new Segment(mesh[i],mesh[i+1],this);
        for(int i=0;i<3;i++) for(int j=0;j<3;j++)
          for(int u=0;u<3;u++) for(int z=0;z<3;z++){
            int ij=9*(3*i+j)+3*u+z;
            if(ij>9*(3*u+z)+3*i+j||ij>9*(3*j+i)+3*z+u||ij>9*(3*z+u)+3*j+i)continue;
            Recurse(v[i],v[j],v[u],v[z],0);
          }
        return $"{G} {L} {N} {box} nodes {count} tests {checkedCorners} near {inside} unresolved {unresolved} margin {worst} deep {Array.FindLastIndex(depths,m=>m>0)} time {t.Elapsed.TotalSeconds} {loc}";
    }
}
