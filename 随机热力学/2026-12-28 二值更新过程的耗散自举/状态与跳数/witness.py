"""Reconstruct the 457-state upper bound from the numerical input, in interval arithmetic."""
from pathlib import Path
import sys,json
from fractions import Fraction as Q

ROOT=Path(__file__).resolve().parent
fixed=ROOT.parent/'固定驱动'
sys.path.insert(0,str(fixed))
from pivot_check import check

if __name__=='__main__':
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError('Use python -B witness.py')
    src=json.loads((fixed/'extension_seeds.json').read_bytes())[-1]
    reference=json.loads((fixed/'extension.json').read_bytes())[-1]
    row=check(src['proposal'])
    assert row==reference and row['states']==457
    assert Q(row['rate'][1])<Q('2.711226868121')
    print(row['states'],row['rate'],row['jumps'])
