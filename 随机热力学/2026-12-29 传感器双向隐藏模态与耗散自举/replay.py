"""Read-only verification. Launch with python -B replay.py from any directory."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import shutil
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
    "joint_local.py", "count_tilt.py", "count_audit.py", "count_bridge.py", "signal/audit.py",
    "signal/strong.py", "signal/weak.py",
    "window/finite.py", "window/audit.py", "window/thresholds.py", "window/order_audit.py",
    "window/witness.py", "window/mix.py", "window/connected.py",
    "window/asymmetric.py", "window/exclusion.py", "window/critical_orders.py",
    "window/sixteen.py", "window/sixteen_audit.py", "window/fourteen.py",
    "window/cubic.py", "window/lead.py", "window/slow.py", "window/repair.py",
    "window/long_audit.py",
    "paper/phase.py",
    "bounds/check.py", "bounds/edge_check.py", "bounds/audit.py",
)


def manifest():
    paths = [p for d in [ROOT, ROOT/"bounds", ROOT/"signal", ROOT/"window", ROOT/"paper"] for p in d.iterdir()
             if p.is_file() and (p.suffix in (".md", ".py", ".json", ".csv", ".ps1", ".cs", ".tex", ".pdf")
                                 or p.name == ".gitattributes")
             and p != ROOT/"replay.json"]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes() if p.suffix==".pdf"
            else p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in sorted(paths)}


def compare():
    expected = json.loads((ROOT/"replay.json").read_bytes())
    actual = manifest()
    changed = sorted(p for p in set(expected)|set(actual) if expected.get(p) != actual.get(p))
    if changed:
        raise ValueError(("Files missing, added or changed", changed))
    print(len(expected), "file hashes verified (LF for text, original bytes for PDF)", flush=True)


if __name__ == "__main__":
    if not __debug__ or sys.argv[1:] not in ([], ["--full"]):
        raise RuntimeError("Run without -O. Optional --full for the integer coverage.")
    compare()
    if sys.argv[1:]:
        print("Verifying joint_cover.ps1", flush=True)
        shell = shutil.which("pwsh")
        if shell is None:
            raise RuntimeError("Use PowerShell 7.4+ to replay the C# interval trees.")
        subprocess.run([shell, "-NoProfile", "-File", str(ROOT/"joint_cover.ps1")],
                       cwd=ROOT, check=True)
        print("Verifying signal/range.ps1", flush=True)
        subprocess.run([shell, "-NoProfile", "-File", str(ROOT/"signal"/"range.ps1")],
                       cwd=ROOT, check=True)
        print("Verifying signal/strong.ps1", flush=True)
        subprocess.run([shell, "-NoProfile", "-File", str(ROOT/"signal"/"strong.ps1")],
                       cwd=ROOT, check=True)
        print("Verifying signal/weak.ps1", flush=True)
        subprocess.run([shell, "-NoProfile", "-File", str(ROOT/"signal"/"weak.ps1")],
                       cwd=ROOT, check=True)
    else:
        print("Checking saved coverage totals only. Use --full to rebuild all interval trees.")
    for name in SCRIPTS:
        print("Verifying", name, flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", str(ROOT/name)], check=True, cwd=ROOT)
    compare()
    print(len(SCRIPTS)+4*int(bool(sys.argv[1:])), "checks passed.")
