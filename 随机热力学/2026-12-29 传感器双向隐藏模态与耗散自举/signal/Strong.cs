// The singular endpoint d -> 1. Compile with CountRange.cs, checked.
public partial class CountRange {
    readonly struct HighRoot {
        public readonly I s,d,r,sx,G,q,n,ratio;
        static I Weighted(I s,I d){
            // s*atanh(d)/d, with the continuous value at s=0.
            I lo=s.l==0?Zero:At(s.l)*((1+At(d.l))/At(s.l)).LogI()/At(d.h);
            I hi=At(s.h)*((1+At(d.h))/At(s.h)).LogI()/At(d.l);
            return new I(lo.l,hi.h);
        }
        static I Psi(I g,I d,I s,I sx){
            I z=Sq(d),W=Sq(g)-z;
            I m=s*(sx+s*((d/g).AtanhI()/d-g/W));
            return Sq(m)+4*z*(1+g)*(g+z)/Sq(W)-1;
        }
        static I RootHigh(I d,I s,I sx){
            long lo=29*S/10,hi=31*S/10;
            Pos(Psi(At(lo),d,s,sx));
            Pos(-Psi(At(hi),d,s,sx));
            long l=lo,h=hi;
            while(h-l>1){
                long m=(l+h)/2;
                if(Psi(At(m),d,s,sx).l>0)l=m;else h=m;
            }
            long L=l;
            l=lo;h=hi;
            while(h-l>1){
                long m=(l+h)/2;
                if(Psi(At(m),d,s,sx).h<0)h=m;else l=m;
            }
            return new I(L,h);
        }
        public HighRoot(I v){
            s=v;r=Sq(s);d=R(1-r).Intersect(Unit);
            Pos(d-Rat(97,100));Pos(Rat(21,100)-s);
            sx=Weighted(s,d);
            G=RootHigh(d,s,sx);
            I g=G,z=Sq(d),W=Sq(g)-z;
            I rem=(d/g).AtanhI()/d-g/W;
            I m=s*(sx+s*rem),u=2*(g+z)/(W*(1+m));
            I Z=Sq(g)+2*g+z+2*g*r*u-Sq(u)*z*r;
            ratio=Pos(2*(g-u*z)*(u+1)/Z);
            q=Pos(1-r*ratio);
            // n/r is positive. The lower bound 2 follows from
            // (1+d)/s > 1.97/.21 > exp(2).
            Pos(2+rem-z*Sq(u)/W);
            I raw=s*(sx+s*(rem-z*Sq(u)/W))/Z;
            Pos(1-raw);
            n=raw.Intersect(Unit);
        }
    }
    readonly partial struct Param {
        public Param(HighRoot info,U k){
            d=info.d;z=d*d;r=info.r;s=info.s;g=info.G+k;
            t=g+d;f=g-d;W=f*t;q=info.q;n=info.n;
            P=(g+q)/W;E=g*P-1;J=(1+g)*P-1+n*r;
            D=1+s*(info.sx+s*((d/g).Atanh()/d-P-n));
            C=2*(2-D);K=g*g+z+2*g*z;
            L=E+n*(g-z);
            Y=z*J+r*L;
            F0=1+t*(P+n*(1+g))/(1-n*W);
            A0=P*d-(d/g).Atanh();
        }
    }
    static I HighBridge(HighRoot b,Param p){
        I g=p.g.x,d=p.d.x,r=p.r.x,z=p.z.x,W=p.W.x;
        return 1-b.s*b.sx-r*((d/g).AtanhI()/d-(g+z)/W)-z*Sq((2*g+1+z)/W);
    }
    I HighValid(Param p){
        I d=p.d.x,r=p.r.x,z=p.z.x,g=p.g.x,W=p.W.x,t=p.t.x;
        I q=p.q.x,n=p.n.x,D=p.D.x,J=p.J.x,beta=n*W;
        I slope=J+(q-1)*(p.F0.x-1)/t;
        U A=p.q-p.n*p.K-p.z*p.J*p.J/p.D;
        U B=p.q+p.n*p.K-p.Y*p.Y/(2-p.D);
        return Lower(q,1-beta,J,slope,D-J*(g-R(W)),2-D,roof-p.F0.x,
            Sq(g+q)-W-2*beta*(g+z)-Sq(beta)*r,HEnd(p),A.a,B.a);
    }
    long minQ=long.MaxValue,minQp=long.MaxValue;
    void Thin(HighRoot b,Param p){
        I d=p.d.x,r=p.r.x,z=p.z.x,g=p.g.x,s=p.s.x,n=p.n.x;
        I F=0,L=0,A=0,B=0,W=0;
        for(int i=0;i<3;i++){
            for(int j=0;j<64;j++){
                I x=Range(j,j+1,64)*(i==1?One:roof);
                Edge t=new Edge(p,i,x,1,cut);
                F=F.Hull(t.F-t.h); L=L.Hull(t.L);
                A=A.Hull(t.u+t.v);B=B.Hull(t.u-t.v);
                W=W.Hull(t.F-t.h+(1+d)*t.L);
            }
        }
        I shift=b.sx+s*((d/g).AtanhI()/d-p.P.x-n);
        I lead=Rat(2,3)-2*shift+s/(1+d)*(2*W+n*B*B+Rat(8,3));
        minQ=Min(minQ,Pos(lead).l);
        I min=Bottom(p,true);
        for(int j=0;j<16;j++){
            I y=Range(184+j,185+j,200);
            I jet=2*(d-y)*F-2*r*L+2*y*(min+p.D.x-4)+8*d*Sq(y)-8*(1+s)*y*Sq(y)/3
                +n*((1+d)*(1-y)*A*A-(1-d)*(1+y)*B*B)/2;
            minQp=Min(minQp,Pos(jet).l);
        }
    }

    public const string StrongHeader="sstep,kstep,inner_step,s_cells,near_boxes,near_tests,near_min,regular_min,rapid_min,thin_boxes,Qminus1scaled,Qderivative,kYY,kWW,middle,sites,local,rectangles,leaves,polynomials,depth,bernstein_min";
    public static string Strong(int step,int dk,int inc){
        return new CountRange().High(step,dk,inc);
    }
    string High(int step,int dk,int inc){
        if(step<1||dk<1||inc<1||62500%step!=0||200000%step!=0||110000%inc!=0||110000%dk!=0)
            throw new ArgumentException("grid");
        cut=3;roof=Rat(33,10);tilt=One;
        const int hr=300,vr=250;
        hRadius=Rat(hr,10000);mRadius=Rat(vr,10000);
        long regular=long.MaxValue,near=0,rapid=long.MaxValue,sites=0,thin=0;
        I midMax=0;
        Bound all=new Bound(0,0);
        for(int i=0;i<200000;i+=step){
            I s=Range(i,i+step,M);
            HighRoot b=new HighRoot(s);
            var edge=new Param(b,Rat(11,100));
            rapid=Min(rapid,Pos(HighBridge(b,edge)).l);
            Bound ck=new Bound(0,0);
            midBound=0;
            bool shortLeft=s.h<=S/16;
            if(shortLeft)Pos(b.d-Rat(92,100)*(1+s));
            for(int k=0;k<110000;k+=inc){
                I w=Range(k,k+inc,M),m=At((w.l+w.h)/2);
                var p=new Param(new Param(b,new U(w,1,0)),new Param(b,new U(m,1,0)),w-m);
                regular=Min(regular,Pos(HighValid(p)).l);
                if(!ContactCheck(p))throw new Exception($"local {i} {k}");
                if(shortLeft){Thin(b,p);++thin;}
                ++near;
                ck=ck.MaxB(Curv(p,false,4));
                midBound=MaxI(midBound,Middle(p));
            }
            all=all.MaxB(ck);
            midMax=MaxI(midMax,midBound);
            Bound cost=ck*(Sq(Rat(dk,M))/8);
            left=shortLeft?At(Rat(-92,100).l):At((-b.d/(1+b.s)).l);
            for(int k=0;k<=110000;k+=dk){
                for(int j=0;j<2;j++){
                    part=j+1;
                    Exterior(new Param(b,Rat(k,M)),cost,cost,hr,vr,300,330);
                    ++sites;
                }
            }
        }
        if(near==0||sites==0||small!=3*sites||nodes!=2*leaves-27*sites||
            pairs!=nodes+81*sites||minFar<=0||minNear<=0||thin!=(62500/step)*(110000/inc))
            throw new Exception("incomplete run");
        return string.Join(",",new long[]{step,dk,inc,200000/step,near,nearTests,minNear,regular,
            rapid,thin,minQ,minQp,all.yy.h,all.ww.h,midMax.h,sites,small,nodes,leaves,pairs,depthMax,minFar});
    }
}
