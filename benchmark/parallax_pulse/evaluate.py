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
        row["fusion_ssim"],
        scores[:, 0].mean(),
        row["fusion_future"],
        scores[1:, 0].mean(),
        row["fusion_psnr"],
        scores[:, 1].mean(),
        hashlib.sha256(output.tobytes()).hexdigest(),
    ]


def main(cache):
    with (ROOT.parent / "parallax_fusion/scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["development"] == "0"]
    assert [r["clip"] for r in rows] == (ROOT / "eval_ids.txt").read_text().split()
    assert len(rows) == 84
    with ProcessPoolExecutor(10) as pool:
        results = list(pool.map(score, [(cache, row) for row in rows]))
    with (ROOT / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "clip",
                "development",
                "fusion_ssim",
                "pulse_ssim",
                "fusion_future",
                "pulse_future",
                "fusion_psnr",
                "pulse_psnr",
                "sha256",
            ]
        )
        writer.writerows(results)
    if results:
        a = np.array([r[2:-1] for r in results], float)
        diff = a[:, 1] - a[:, 0]
        draws = np.random.default_rng(125).choice(diff, (20000, len(diff))).mean(1)
        print(len(a), a.mean(0), sum(diff > 0), np.quantile(draws, [0.025, 0.975]))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
