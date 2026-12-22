"""Fit in a fresh directory with only the 80 allowlisted clips."""

import os
import subprocess
import sys
from pathlib import Path

from .model import ROOT


def main(cache, work):
    from benchmark.parallax_fusion.model import ROOT as base

    for name in ("train_ids.txt", "eval_ids.txt"):
        if (ROOT / name).read_bytes() != (base / name).read_bytes():
            raise ValueError("Split differs from Fusion")
    from benchmark.parallax_fusion.train import main as fit_base

    fit_base(cache, work)
    (work / "prismdata").mkdir()

    def run(module, *args):
        subprocess.run(
            [sys.executable, "-m", f"benchmark.parallax_pulse.{module}", *args],
            env={**os.environ, "PYTHONPATH": str(ROOT.parents[1])},
            cwd=work,
            check=True,
        )

    run("prepare")
    run("detail")
    for m in range(4):
        run("fit", str(m))
    run("pack")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
