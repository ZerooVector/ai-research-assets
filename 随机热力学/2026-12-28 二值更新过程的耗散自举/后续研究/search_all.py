"""Regenerate discovery data only, in a new empty directory."""
import os
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
if __name__=="__main__":
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[name] = "1"
    from pair_search import solve

    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True,exist_ok=False)
    os.chdir(output)
    for file in sorted(HERE.glob("*_*_*.json")):
        obj = json.loads(file.read_bytes())
        print(file.name,flush=True)
        solve(obj['n'],obj['lam'],obj['mode'],quadratic="left" in obj,
              focus="fine_" in file.name,base=obj.get("base",0))
        assert (output/file.name).is_file()
