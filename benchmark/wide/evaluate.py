"""Score the full 81 frames and separately measure the remaining 80."""

import argparse
import concurrent.futures
import csv
import hashlib
from pathlib import Path

import cv2
import download
import metrics
import numpy as np
import predict
import prepare

NAMES = predict.METHODS


def score(d, clip, folder):
    truth = d["rgb"]
    values = []
    path = predict.predictions(truth[0].copy(), d["cam"].copy(), d["K"].copy())
    for gt, guesses in zip(truth, path, strict=True):
        gray = cv2.cvtColor(gt, cv2.COLOR_BGR2GRAY)
        values.append(
            [
                (
                    metrics._psnr(gt, x),
                    metrics._ssim_gray(gray, cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)),
                )
                for x in guesses
            ]
        )
    a = np.array(values)
    assert a.shape == (81, len(NAMES), 2) and np.all(np.isfinite(a))
    assert np.allclose(a[0], (99.0, 1.0))
    out = folder / (clip + ".npz")
    with out.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, values=a, n=d["n"], nc=d["nc"], names=np.array(NAMES))
    out.with_suffix(".part").replace(out)


def aggregate(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for p in sorted(folder.glob("*.npz")):
        with np.load(p, allow_pickle=False) as d:
            assert list(d["names"]) == list(NAMES)
            clip = p.stem
            split = "real" if clip.isdigit() else "synthetic"
            v = d["values"]
            row = {
                "clip": clip,
                "split": split,
                "source_frames": int(d["n"]),
                "source_poses": int(d["nc"]),
            }
            for idx, m in enumerate(NAMES):
                for start, suffix in [(0, ""), (1, "_without_first")]:
                    for score_i, metric in enumerate(["psnr", "ssim"]):
                        row[m + "_" + metric + suffix] = round(
                            float(np.mean(v[start:, idx, score_i])), 4
                        )
            records.append(row)
    if not records:
        return

    def save(rows, path):
        with path.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    summary = []
    for split in ["all", "real", "synthetic"]:
        sl = [r for r in records if r["split"] == split or split == "all"]
        if not sl:
            continue
        for m in NAMES:
            row = {"split": split, "n": len(sl), "method": m}
            for field in ["psnr", "ssim", "psnr_without_first", "ssim_without_first"]:
                row[field] = round(float(np.mean([r[m + "_" + field] for r in sl])), 7)
            summary.append(row)
    save(records, out / "clips.csv")
    save(summary, out / "summary.csv")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--workers", type=int, default=3)
    p.add_argument(
        "--available", action="store_true", help="Allow a partial subset for testing"
    )
    a = p.parse_args()
    results = a.out / "metrics"
    results.mkdir(parents=True, exist_ok=True)
    syn, real, check = download.files()
    src = syn + real
    if a.available:
        src = [row for row in src if (a.raw / row[0]).is_file()]
    if not src:
        raise FileNotFoundError("No clips. Run download.py first.")

    def process(row):
        name, _, digest = row
        f = a.raw / name
        paths = [(f, digest)]
        if f.suffix == ".mp4":
            paths.append((f.with_suffix(".npz"), check[f.stem + ".npz"]))
        for path, sha in paths:
            with path.open("rb") as s:
                if hashlib.file_digest(s, "sha256").hexdigest() != sha:
                    raise ValueError(path)
        score(prepare.load(f), f.stem, results)

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for i, _ in enumerate(pool.map(process, src), 1):
            if i % 10 == 0:
                print(i, "of", len(src), "complete", flush=True)
    if {p.stem for p in results.glob("*.npz")} != {Path(s[0]).stem for s in src}:
        raise ValueError("Output directory contains other clips. Choose a fresh --out.")
    for row in aggregate(results, a.out):
        print(row)


if __name__ == "__main__":
    main()
