"""Reconstruct the split without loading any target frames."""

import csv

import numpy as np

from .model import ROOT


def split():
    with (ROOT.parent / "parallax_motion/scores.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == len({r["clip"] for r in rows}) == 164
    extra = np.random.default_rng(2026).choice(
        [i for i, r in enumerate(rows) if r["development"] == "0"], 36, replace=False
    )
    for i in extra:
        rows[i]["development"] = "1"
    assert sum(int(r["development"]) for r in rows) == 80
    return rows
