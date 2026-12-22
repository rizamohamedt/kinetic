"""Score every real clip with the MemoBench ALL frame indices and SSIM kernel."""

import csv
import hashlib
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from benchmark.metrics import _psnr, _ssim_gray
from benchmark.wide.prepare import load

from .model import predict

ROOT = Path(__file__).resolve().parent
cv2.setNumThreads(1)


def evaluate(job):
    row, raw, cache = job
    key = row["clip"]
    if cache:
        with np.load(cache / (key + ".npz")) as z:
            cam, k = z["cam"], np.diag([5.0, 360 / 128, 1.0]) @ z["K"]
        frames = np.load(raw / (key + ".npy"), mmap_mode="r")
    else:
        z = load(raw / (key + ".mp4"))
        frames, cam, k = z["rgb"], z["cam"], z["K"]
    assert frames.shape == (81, 360, 640, 3)
    digest = hashlib.sha256()
    out = predict(frames[0].copy(), cam.copy(), k.copy())

    def gray(x):
        return cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)

    scores = []
    for ref, gen in zip(frames, out, strict=True):
        digest.update(gen.tobytes())
        scores.append((_ssim_gray(gray(ref), gray(gen)), _psnr(ref, gen)))
    s = np.array(scores)
    assert np.isfinite(s).all() and s[0, 0] == 1
    return [
        key,
        row["development"],
        row["wide_frozen_ssim"],
        row["wide_ssim"],
        s[:, 0].mean(),
        round(float(s[:, 0].mean()), 4),
        s[1:, 0].mean(),
        row["wide_psnr"],
        s[:, 1].mean(),
        digest.hexdigest(),
    ]


def main(raw, cache=None):
    with (ROOT.parent / "parallax_v2/scores/clips.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len({r["clip"] for r in rows}) == len(rows) == 164
    with ProcessPoolExecutor(7) as pool:
        results = list(pool.map(evaluate, ((r, raw, cache) for r in rows)))
    with (ROOT / "scores.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "clip",
                "development",
                "repeat_ssim",
                "v2_ssim",
                "detail_ssim",
                "detail_rounded",
                "detail_future",
                "v2_psnr",
                "detail_psnr",
                "sha256",
            ]
        )
        writer.writerows(results)
    for group in ("1", "0", None):
        a = np.array(
            [r[2:-1] for r in results if group is None or r[1] == group], float
        )
        d = a[:, 2] - a[:, 1]
        boot = np.random.default_rng(211).choice(d, (20000, len(d))).mean(1)
        print(len(a), a.mean(0), sum(d > 0), np.percentile(boot, [2.5, 97.5]))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
