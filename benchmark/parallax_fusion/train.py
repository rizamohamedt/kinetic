"""Fit in a fresh directory with only the 80 allowlisted clips."""

import os
import subprocess
import sys
from pathlib import Path

from .model import ROOT


def main(cache, work):
    keys = (ROOT / "train_ids.txt").read_text().split()
    excluded = (ROOT / "eval_ids.txt").read_text().split()
    if len(keys) != len(set(keys)) or len(keys) != 80 or set(keys) & set(excluded):
        raise ValueError("Invalid training split")
    work.mkdir(parents=True, exist_ok=False)
    for sub in ("clean80", "pcache", "models", "combo", "patches"):
        (work / sub).mkdir()
    for key in keys:
        path = (cache / (key + ".npz")).resolve(strict=True)
        (work / "clean80" / (key + ".npz")).symlink_to(path)
    (work / "train80.txt").write_text("\n".join(keys) + "\n")

    def run(module, *args):
        subprocess.run(
            [sys.executable, "-m", f"benchmark.parallax_fusion.{module}", *args],
            env={**os.environ, "PYTHONPATH": str(ROOT.parents[1])},
            cwd=work,
            check=True,
        )

    run("precomp")
    run("fit", "folds")
    run("renders")
    run("makebl")
    run("trainbl")
    for m in range(4):
        run("fit", str(m))
    run("pack")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
