"""Transport a single rational certificate to an entire q interval."""
import csv
from verify import ROOT, F, neglog, sqrt_down, verify, json, rounded

def baseline(q):
    # In the tested range the reduction of -ln q uses <=5 doublings.
    assert F(19,400)<=q<=F(29,500)
    low=neglog(q)
    upper=low+F(12,10**14)
    root=sqrt_down(q)
    return (2*(1-q)*low+4*(1+q-2*(root+F(1,10**14))))/3, (2*(1-q)*upper+4*(1+q-2*root))/3

def band(spectral=False):
    source="corrected_640_18.0.json" if spectral else "candidate_960_-1.535.json"
    eps=F(1,10**6)
    cert=verify(source,eps)
    raw=json.loads((ROOT/source).read_text(),parse_float=F)
    u,w,c,m,k,D=[rounded(raw["values"][v]) for v in "uwcmkD"]
    u+=eps
    k+=eps
    c+=eps
    lam=raw["lam"]
    a0=F(19,21)
    d0=(3+lam)/a0
    C0=(1+lam)*d0+a0
    assert C0>0 and w<0 and D>0
    if spectral:
        assert m<0 and lam==18
    else:
        assert m>0 and lam<-1 and 'H' not in raw
    def aux(q):
        a=(1-q)/(1+q)
        d=(3+lam)/a
        assert (lam+2)**2>1-a*a
        C=(1+lam)*d+a
        assert C>0
        return C0/C,d,a
    def bound(l,r):
        sl,dl,al=aux(l)
        sr,dr,ar=aux(r)
        if spectral:
            # For lam>0, s decreases, and H <= 4.
            assert sl>=sr and dl<=dr and al>=ar
            dw=sqrt_down(1-ar*ar)-sqrt_down(1-a0*a0)
            b=-(u+c+k+w*(sr*(dl+ar)-d0)+m*(sr*dl-d0)+D*(1-ar*ar)+max(0,4*dw))
            assert b>0
            return b*(1+l)/3
        assert sl<=sr and dl<=dr and al>=ar
        b=-(u+c+k+w*(sl*(dl+ar)-d0)+m*(sr*dr-d0)+D*(1-ar*ar))
        assert b>0
        return b*(1+l)/3
    q0=F(1,20)
    assert bound(q0,q0)==F(cert["lower_num"],cert["lower_den"])
    print("baseline",*[float(v) for v in baseline(q0)])
    start,end=(F(1,20),F(29,500)) if spectral else (F(19,400),F(13,250))
    samples=4096 if spectral else 2048
    step=(end-start)/samples
    rows=[]
    for j in range(samples):
        l=start+j*step
        r=l+step
        lo=bound(l,r)
        # Baseline decreases for 0<q<1 (both terms).
        b=baseline(l)[1]
        gap=lo-b
        assert gap>F(1,1000)
        rows.append(dict(q_left=str(l),q_right=str(r),bound_floor_12=lo*10**12//1,
                         base_ceil_12=-((-b)*10**12//1),gap_floor_12=gap*10**12//1))
    print("guaranteed gap * 1e12",min(row["gap_floor_12"] for row in rows))
    with (ROOT/("spectral_band.csv" if spectral else "band.csv")).open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

if __name__=="__main__":
    band()
    band(True)
