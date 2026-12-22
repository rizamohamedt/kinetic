"""Compile the three small CPU libraries locally. No package manager needed."""

import subprocess, sys
from pathlib import Path

for name in ("rapid", "handheld", "fastsyn"):
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name(name + ".py"))], check=True
    )
