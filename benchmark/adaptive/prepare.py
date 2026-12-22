"""Convert real MemoBench videos to the square evaluation cache."""

import csv
import sys
from pathlib import Path

import numpy as np

from benchmark.prepare import load

from .model import ROOT


def prepare(raw, output):
    output.mkdir(exist_ok=False, parents=True)
    with (ROOT.parent / "parallax_v2/scores/clips.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["clip"]
            np.savez(output / (key + ".npz"), **load(raw / (key + ".mp4")))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
