"""Score real MemoBench clips independently at 128 square and 640 × 360."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import sys

import cv2
import numpy as np

from parallax_v2 import predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from metrics import _psnr, _ssim_gray
import download
import prepare
from wide import prepare as widescreen

cv2.setNumThreads(1)


def inputs(key, raw, cache, wide_cache, checks):
    if cache:
        with np.load(cache / "data" / f"{key}.npz", allow_pickle=False) as z:
            targets, cam, k = z["rgb"], z["cam"], z["K"]
        revisit = np.load(cache / "returns" / f"{key}.npy", allow_pickle=False)
        wide = np.load(wide_cache / f"{key}.npy", allow_pickle=False, mmap_mode="r")
    else:
        import revisit as annotations

        video = raw / f"{key}.mp4"
        for f in (video, video.with_suffix(".npz")):
            with f.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != checks[f.name]:
                    raise ValueError(f"File digest mismatch for {f.name}")
        d = prepare.load(video)
        targets, cam, k = d["rgb"], d["cam"], d["K"]
        revisit = annotations.load(video)
        wide = widescreen.load(video)["rgb"]
    if (
        targets.shape != (81, 128, 128, 3)
        or wide.shape != (81, 360, 640, 3)
        or targets.dtype != np.uint8
        or wide.dtype != np.uint8
        or cam.shape != (81, 4, 4)
        or k.shape != (81, 3, 3)
        or not 1 <= len(revisit) < 81
    ):
        raise ValueError(f"Unexpected dimensions for {key}")
    return targets, wide, cam, k, revisit


def score(job):
    key, raw, cache, wide_cache, checks = job
    small, wide, cam, k, revisit = inputs(key, raw, cache, wide_cache, checks)
    k_wide = np.diag([640 / 128, 360 / 128, 1.0]) @ k
    # Only input images and camera arrays cross this boundary.
    square_out = predict(small[0].copy(), cam.copy(), k.copy())
    wide_out = predict(wide[0].copy(), cam.copy(), k_wide.copy())
    digests = [hashlib.sha256(), hashlib.sha256()]

    def compare(a, b, hasher):
        if b.shape != a.shape or b.dtype != np.uint8:
            raise ValueError("Bad output tensor")
        hasher.update(b.tobytes())
        return _ssim_gray(
            cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        ), _psnr(a, b)

    frames = []
    for j, (ref, full, a, b) in enumerate(
        zip(small, wide, square_out, wide_out, strict=True)
    ):
        if j == 0 and (not np.array_equal(a, ref) or not np.array_equal(b, full)):
            raise ValueError("First frame must be preserved")
        ret = _psnr(revisit[j - 81], a) if j >= 81 - len(revisit) else ""
        frames.append(
            [key, j, *compare(ref, a, digests[0]), ret, *compare(full, b, digests[1])]
        )
    return frames, [key] + [d.hexdigest() for d in digests]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--raw",
        type=Path,
        help="Original MemoBench MP4 and camera NPZ pairs in one directory",
    )
    g.add_argument("--cache", type=Path, help="Existing Kinetic data and returns cache")
    parser.add_argument(
        "--wide-cache",
        type=Path,
        help="81-frame BGR .npy per clip from original footage",
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path("recomputed"))
    opt = parser.parse_args()
    if bool(opt.cache) != bool(opt.wide_cache) or opt.workers < 1:
        parser.error(
            "Use --cache together with --wide-cache and a positive worker count"
        )
    _, real, checks = download.files()
    jobs = [
        (Path(item[0]).stem, opt.raw, opt.cache, opt.wide_cache, checks)
        for item in sorted(real)
    ]
    opt.out.mkdir(exist_ok=True, parents=True)
    with (
        ProcessPoolExecutor(opt.workers) as pool,
        (opt.out / "frames.csv").open("w", newline="") as f,
        (opt.out / "outputs.csv").open("w", newline="") as g,
    ):
        out = csv.writer(f, lineterminator="\n")
        hashes = csv.writer(g, lineterminator="\n")
        out.writerow("clip frame ssim psnr revisit_psnr wide_ssim wide_psnr".split())
        hashes.writerow(["clip", "square_sha256", "wide_sha256"])
        for i, (frames, record) in enumerate(pool.map(score, jobs), 1):
            out.writerows(frames)
            hashes.writerow(record)
            if i % 20 == 0 or i == len(jobs):
                print(i, flush=True)
    from report import summarize

    summarize(opt.out)


if __name__ == "__main__":
    main()
