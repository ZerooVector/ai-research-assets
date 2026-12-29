"""Run inside the checkout. Does not regenerate or overwrite evidence."""
import sys
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
for script in ("check.py","activity.py","audit.py","identities.py","上界/chain.py",
               "上界/reverse.py","上界/family.py"):
    print("Checking",script,flush=True)
    subprocess.run([sys.executable,"-B",str(root/script)],check=True,cwd=root)
print("All checks passed.")
