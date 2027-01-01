"""Check both the state budget and conversion back to the original clock."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"严格改善"))
from budget import floors, bound


def new(m):
    return 6*m-2+floors(m)


def table():
    out = ["B_in,N_in,N_old,N_new,N_real_spectrum,N_full_rank_or_positive,N_removed"]
    for m in (2, 3, 4, 5, 9, 10, 16, 30, 48, 49, 99, 100, 456, 960, 1360, 10**6):
        a, b = bound(m), new(m)
        assert a-b == 2*m+2 and m+2 <= 4*m <= b < new(m+1)
        out.append(",".join(map(str, (m, m+1, a+1, b+1, 4*m+1, m+3, a-b))))
    return "\n".join(out)+"\n"


def check():
    n = 0
    for m in range(2, 201):
        f = floors(m)
        E = 2*(m-1)+f
        for b in range(1, m+1):
            q = m-b+2
            for r in range(3, q+1):
                k = q+1-r
                assert k >= 1
                budget = (m+k)+(q+1+k)
                assert budget == 4*m-3*b+3-2*(r-3)
                assert m+2 <= budget <= 4*m
                assert budget+E <= 6*m-2+f
                n += 1
    assert new(48) == 466 and new(1360) == 17962
    rows = []
    for t in (49, 100, 1361):
        sizes = [t]
        for _ in range(4):
            sizes.append(1+new(sizes[-1]-1))
        rows.append(sizes)
    return dict(counts=n, strict_total_states=rows)


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--write"]):
        raise RuntimeError("usage: python -B counts.py [--write]")
    data = check()
    for name, result in (("budget.csv", table()),
                         ("budget.json", json.dumps(data, indent=2)+"\n")):
        f = ROOT/name
        if sys.argv[1:]:
            f.write_text(result, encoding="utf8", newline="\n")
        assert f.read_text(encoding="utf8") == result
    print(data["counts"], "budget counts verified")


if __name__ == "__main__":
    main()
