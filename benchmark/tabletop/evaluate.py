"""Evaluate one fixed tabletop renderer on the real 128 × 128 benchmark."""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))

import download
from metrics import _psnr, _ssim_gray
from score import load

from tabletop import predict

SOURCE = "348e9e2fbcb5290d4690fdd5b6dc6991ebf9c302d47ace63b063c3eaa87be94e"
METRICS = ("ssim", "psnr", "revisit_psnr", "ssim_without_first", "psnr_without_first")


def score(item, checks, cache, raw):
    key = Path(item[0]).stem
    target, cam, K, revisit = load(cache, raw, item, checks)
    if (
        target.shape != (81, 128, 128, 3)
        or target.dtype != np.uint8
        or not 1 <= len(revisit) < len(target)
    ):
        raise ValueError("Unexpected ground truth for " + key)
    predicted = np.stack(list(predict(target[0].copy(), cam.copy(), K.copy())))
    if (
        predicted.shape != target.shape
        or predicted.dtype != target.dtype
        or not np.array_equal(predicted[0], target[0])
    ):
        raise ValueError("Unexpected output for " + key)
    records = []
    for i, (ref, frame) in enumerate(zip(target, predicted, strict=True)):
        ssim = _ssim_gray(
            cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY),
            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
        )
        psnr = _psnr(ref, frame)
        ret = (
            _psnr(revisit[i - len(predicted)], frame)
            if i >= len(predicted) - len(revisit)
            else ""
        )
        records.append((key, i, ssim, psnr, ret))
    return key, hashlib.sha256(predicted).hexdigest(), records


def reduce_clip(records):
    return dict(
        zip(
            METRICS,
            (
                fmean(r[2] for r in records),
                fmean(r[3] for r in records),
                fmean(r[4] for r in records if r[4] != ""),
                fmean(r[2] for r in records[1:]),
                fmean(r[3] for r in records[1:]),
            ),
            strict=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--cache", type=Path)
    origin.add_argument("--raw", type=Path)
    parser.add_argument("--out", type=Path, default=Path("recomputed"))
    parser.add_argument(
        "--development",
        action="store_true",
        help="Only evaluate the original 12 development clips",
    )
    options = parser.parse_args()
    if hashlib.sha256((HERE / "tabletop.py").read_bytes()).hexdigest() != SOURCE:
        raise ValueError("Renderer changed")
    cv2.setNumThreads(1)
    if options.raw is not None:
        __import__("revisit")
    _, entries, checks = download.files()
    development = {Path(e[0]).stem for e in entries[:12]}
    if options.development:
        entries = entries[:12]
    entries = sorted(entries)
    out = options.out
    out.mkdir(parents=True, exist_ok=True)

    def one(entry):
        return score(entry, checks, options.cache, options.raw)

    clips = []
    with ThreadPoolExecutor(2) as pool, (out / "frames.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("clip", "frame0_based", "ssim", "psnr", "revisit_psnr"))
        for i, (key, digest, records) in enumerate(pool.map(one, entries), 1):
            writer.writerows(records)
            clips.append(
                {
                    "clip": key,
                    "development": int(key in development),
                    "pixel_sha256": digest,
                    **reduce_clip(records),
                }
            )
            if i % 32 == 0:
                print(i, flush=True)
    # Open comparison scores only after the whole requested split was rendered.
    with (ROOT / "research" / "scores" / "clips.csv").open(newline="") as src:
        refs = {r["clip"]: r for r in csv.DictReader(src) if r["split"] == "real"}
    for row in clips:
        ref = refs[row["clip"]]
        if row["development"] != int(ref["development"]):
            raise ValueError("Development subset mismatch")
        for metric in METRICS:
            row["parallax_" + metric] = float(ref["real3_" + metric])
    with (out / "clips.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(clips[0]))
        writer.writeheader()
        writer.writerows(clips)
    summary = {"source_sha256": SOURCE}
    for name, subset in (
        ("real_development", 1),
        ("real_outside_development", 0),
        ("real", None),
    ):
        if options.development and subset != 1:
            continue
        group = [row for row in clips if subset is None or row["development"] == subset]
        result = {"n": len(group)}
        for m in METRICS:
            changes = [r[m] - r["parallax_" + m] for r in group]
            result[m] = {
                "mean": round(fmean(r[m] for r in group), 9),
                "delta": round(fmean(changes), 9),
                "wins": sum(d > 5e-10 for d in changes),
                "ties": sum(abs(d) <= 5e-10 for d in changes),
                "losses": sum(d < -5e-10 for d in changes),
            }
        summary[name] = result
        print(name, result, flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
