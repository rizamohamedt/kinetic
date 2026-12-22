"""Compare enlarged Parallax v1 and the coarse v2 layer on the wide targets."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import inputs, download, ROOT
from metrics import _ssim_gray, _psnr
import parallax_v2

sys.path.insert(0, str(ROOT / "research"))
import real3


def compare(job):
    key, raw, checks = job
    a, wide, cam, k, _ = inputs(key, raw, None, None, checks)
    # The legacy renderer receives the original 128-square resize. The
    # ablation receives the same widescreen source as v2, with no fine band.
    old = real3.predict(a[0].copy(), cam, k)
    base = parallax_v2._coarse(
        cv2.resize(wide[0], (128, 128), interpolation=cv2.INTER_AREA),
        parallax_v2.corrected_path(cam),
        k,
    )
    means = []
    for i, (ref, v1, low) in enumerate(zip(wide, old, base, strict=True)):
        vals = []
        gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        for y in (
            cv2.resize(v1, (640, 360)),
            wide[0] if i == 0 else cv2.resize(low, (640, 360)),
        ):
            vals.extend(
                [_ssim_gray(gray, cv2.cvtColor(y, cv2.COLOR_BGR2GRAY)), _psnr(ref, y)]
            )
        means.append(vals)
    return [key, *np.mean(means, axis=0)]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("controls.csv"))
    args = parser.parse_args()
    _, real, checks = download.files()
    jobs = [(Path(item[0]).stem, args.raw, checks) for item in sorted(real)]
    with ProcessPoolExecutor(args.workers) as pool, args.out.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ("clip", "enlarged_v1_ssim", "enlarged_v1_psnr", "base_ssim", "base_psnr")
        )
        w.writerows(pool.map(compare, jobs))
