"""Evaluate a locked model with the existing 81-frame protocol."""

import csv
import hashlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmark.metrics import _psnr, _ssim_gray

from .model import ROOT, predict
from .split import split


def score(job):
    cache, row = job
    warnings.simplefilter("error", RuntimeWarning)
    cv2.setNumThreads(1)
    with np.load(cache / (row["clip"] + ".npz")) as f:
        frames = f["rgb"]
        output = predict(frames[0].copy(), f["cam"], f["K"])

    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)

    output = np.stack(list(output))
    assert (
        frames.shape == output.shape == (81, 128, 128, 3) and output.dtype == np.uint8
    )
    assert np.array_equal(frames[0], output[0])
    scores = np.array(
        [
            (_ssim_gray(gray(x), gray(y)), _psnr(x, y))
            for x, y in zip(frames, output, strict=True)
        ]
    )
    assert scores.shape == (81, 2) and np.isfinite(scores).all()
    return [
        row["clip"],
        row["development"],
        row["motion_ssim"],
        scores[:, 0].mean(),
        row["motion_future"],
        scores[1:, 0].mean(),
        row["motion_psnr"],
        scores[:, 1].mean(),
        hashlib.sha256(output.tobytes()).hexdigest(),
    ]


def main(cache):
    rows = split()
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(score, [(cache, row) for row in rows]))
    with (ROOT / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "clip",
                "development",
                "motion_ssim",
                "align_ssim",
                "motion_future",
                "align_future",
                "motion_psnr",
                "align_psnr",
                "sha256",
            ]
        )
        writer.writerows(results)
    for group in ["1", "0", None]:
        a = np.array(
            [r[2:-1] for r in results if group is None or r[1] == group], float
        )
        diff = a[:, 1] - a[:, 0]
        draws = np.random.default_rng(125).choice(diff, (20000, len(diff))).mean(1)
        print(len(a), a.mean(0), sum(diff > 0), np.quantile(draws, [0.025, 0.975]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
