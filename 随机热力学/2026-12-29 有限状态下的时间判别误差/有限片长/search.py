"""Optional floating-point rediscovery. Run in an empty scratch directory."""
from engine import *
from refine import refined
from propose import snapped


def rough(n,seed):
    if seed<2:
        opt(n,seed,[(38,14,35),(83,16,45),(174,18,50),(401,20,50)],
            spread=[0,.012][seed])
    else:
        opt(n,seed,[(75,15,50),(186,17,45),(360,19,45)],spread=[.005,.015,.035,.055,.1][seed-2])


def four():
    e,co,L,y=setup(4);env=(4,e,co,L)
    y=np.array(json.loads(Path('refine4_0.json').read_text())[-1]["y"])
    F,p,t,j,h=network(y,env)
    cur=(j/j[-1]*10**10).round().astype(int)
    cur=(L@cur[co]).astype(int)
    return dict(n=4,seed=0,cut=33,scale="21/20",current=cur.tolist(),
                weight=(h/h[-1]*10**10).round().astype(int).tolist(),
                score=(t/t[-1]*10**10).round().astype(int).tolist())


if __name__=="__main__":
    if any(Path.cwd().iterdir()):
        raise RuntimeError("Start from an empty scratch directory.")
    plans=[(4,0),(5,3),(7,3)]
    if sys.argv[1:]==["--all"]:
        for n in (4,5,7):
            for s in range(7):rough(n,s)
        plans+=[(7,2),(7,1)]
    else:
        assert not sys.argv[1:]
        for n,s in plans:rough(n,s)
    for n,s in plans:refined(n,s)
    out=[four(),snapped(5,3,980),snapped(7,3,920)]
    Path("rediscovered.json").write_text(json.dumps(out,indent=2)+"\n")
