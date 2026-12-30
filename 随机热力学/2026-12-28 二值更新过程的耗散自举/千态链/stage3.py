from preserve import generate
from growth import *
from pivot_check import check
import growth
def main():
    out=Path(sys.argv[1]);out.mkdir(exist_ok=False)
    rec=read(sys.argv[2])["proposal"]
    growth.seed=lambda n,r:generate(n,r,0,2)
    for step in sys.argv[3:]:
        n,nit=map(int,step.split('/'))
        q=improve(n,rec,nit)
        rec=q['proposal']
        with (out/f"{n}.json").open('x',encoding='utf8',newline='\n') as f:
            json.dump(q,f,indent=1)
            f.write('\n')
        res=check(rec)
        print(n,res["rate"],res["jumps"],flush=True)
        (out/f"{n}_verified.json").write_text(json.dumps(res,indent=1)+"\n",encoding="utf8",newline="\n")
if __name__=="__main__":main()
