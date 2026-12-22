"""Evaluate out-of-fold corrections with the fixed v2 renderer."""

import csv
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmark.metrics import _ssim_gray
from benchmark.parallax_align.model import ROOT, correct
from benchmark.parallax_v2.parallax_v2 import predict

cv2.setNumThreads(1)


def score(job):
    warnings.simplefilter("error", RuntimeWarning)
    cache, idx, row = job
    z = np.load(cache / (row["clip"] + ".npz"))
    a = z["rgb"]
    cam = z["cam"]
    k = z["K"]
    with np.load(ROOT / f"cross{idx % 4}.npz") as weights:
        intr = correct(cam, k, weights)

    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)

    scores = [
        _ssim_gray(gray(p), gray(t))
        for p, t in zip(predict(a[0].copy(), cam, intr), a, strict=True)
    ]
    return [row["clip"], idx % 4, row["ssim"], np.mean(scores), np.mean(scores[1:])]


if __name__ == "__main__":
    with (ROOT.parent / "parallax_v2/scores/clips.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with ProcessPoolExecutor(9) as ex:
        a = list(ex.map(score, [(Path(sys.argv[1]), i, r) for i, r in enumerate(rows)]))
    with open(ROOT / "cross_validation.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["clip", "fold", "v2_ssim", "corrected_ssim", "corrected_future"])
        w.writerows(a)
    for g in [0, 1, 2, 3, None]:
        b = np.array([r[2:] for r in a if g is None or r[1] == g], float)
        d = b[:, 1] - b[:, 0]
        print(
            len(b),
            b.mean(0),
            sum(d > 0),
            np.percentile(
                np.random.default_rng(12).choice(d, (20000, len(d))).mean(1),
                [2.5, 97.5],
            ),
        )
