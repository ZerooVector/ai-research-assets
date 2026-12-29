"""Read-only verification. Launch with python -B replay.py from any directory."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = (
    "examples.py", "resonance.py", "endpoints.py", "five.py", "return_check.py",
    "word_count.py", "word_audit.py", "budget_check.py", "ladder.py", "mesh_check.py",
    "refine_check.py", "mode_check.py", "closed_check.py", "closed_dual.py",
    "asym_check.py", "local_check.py", "local_chain.py", "correlation_check.py", "visible_check.py",
    "global_check.py", "global_audit.py", "moment_planes.py",
    "threshold.py", "curvature.py", "two_moments.py", "moment_audit.py",
    "rapid_threshold.py", "rapid_examples.py", "rapid_audit.py",
    "bounds/check.py", "bounds/edge_check.py", "bounds/audit.py",
)


def manifest():
    paths = [p for d in [ROOT, ROOT/"bounds"] for p in d.iterdir()
             if p.is_file() and p.suffix in (".md", ".py", ".json", ".csv")
             and p != ROOT/"replay.json"]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(paths)}


def compare():
    expected = json.loads((ROOT/"replay.json").read_bytes())
    actual = manifest()
    changed = sorted(p for p in set(expected)|set(actual) if expected.get(p) != actual.get(p))
    if changed:
        raise ValueError(("Files missing, added or changed", changed))
    print(len(expected), "file hashes verified (LF)", flush=True)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 1:
        raise RuntimeError("Run without -O or additional arguments.")
    compare()
    for name in SCRIPTS:
        print("Verifying", name, flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT/name)], check=True, cwd=ROOT)
    compare()
    print(len(SCRIPTS), "checks passed.")
