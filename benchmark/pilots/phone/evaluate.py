"""Score the first 80 future RGB frames of each Record3D capture."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
from fetch import clipfile, verify
from project import METHODS, predict
from recording import FRAMES, rgb, scene


def psnr(error):
    return 10 * np.log10(255**2 / np.asarray(error))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def evaluate(path, clip_id):
    first, depth, poses, K, dt = scene(path)
    # Generate every prediction before the scoring pass reads any target.
    outputs = list(predict(first, depth, poses, K, dt))
    if len(outputs) != FRAMES - 1:
        raise ValueError("Incorrect horizon")
    scores = []
    with zipfile.ZipFile(path) as bundle:
        for j, pred in enumerate(outputs, 1):
            y = rgb(bundle, j).astype(np.float64)
            row = {"clip_id": clip_id, "frame": j, "seconds": float(dt[j])}
            for name in METHODS:
                row[name + "_mse"] = float(np.mean((y - pred[name]) ** 2))
            scores.append(row)
    clip = {
        "clip_id": clip_id,
        "duration_s": float(dt[-1]),
        "largest_gap_ms": float(1000 * np.diff(dt).max()),
        "source_depth_median_m": float(np.nanmedian(depth)),
        "source_depth_coverage": float(np.isfinite(depth).mean()),
        "max_camera_offset_m": float(
            np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1).max()
        ),
        "first_rgb_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
        "first_depth_sha256": hashlib.sha256(depth.astype("<f4").tobytes()).hexdigest(),
    }
    for name in METHODS:
        z = np.array([row[name + "_mse"] for row in scores])
        clip[name + "_mse"] = float(z.mean())
        clip[name + "_psnr"] = float(psnr(z.mean()))
        clip[name + "_frame_psnr"] = float(psnr(z).mean())
    return clip, scores


def aggregate(clips, rows):
    results = {
        "clips": len(clips),
        "targets": len(rows),
        "targets_per_clip": FRAMES - 1,
        "methods": {},
    }
    errors = np.array([[r[name + "_mse"] for name in METHODS] for r in rows])
    by_clip = np.array([[c[name + "_mse"] for name in METHODS] for c in clips])
    omit = (by_clip.sum(0) - by_clip) / (len(clips) - 1)
    for j, name in enumerate(METHODS):
        z = errors[:, j]
        gains = psnr(omit[:, j]) - psnr(omit[:, 0])
        results["methods"][name] = {
            "mse": float(z.mean()),
            "mse_unit": float(z.mean() / 255**2),
            "pooled_psnr": float(psnr(z.mean())),
            "mean_frame_psnr": float(psnr(z).mean()),
            "mean_clip_psnr": float(psnr(by_clip[:, j]).mean()),
            "pooled_gain_db": float(psnr(z.mean()) - psnr(errors[:, 0].mean())),
            "static_to_method_mse_ratio": float(errors[:, 0].mean() / z.mean()),
            "clips_better_than_static": int((by_clip[:, j] < by_clip[:, 0]).sum()),
            "clips_where_lidar_beats_method": int(
                (by_clip[:, -1] < by_clip[:, j]).sum()
            ),
            "leave_one_clip_out_gain_db": [float(gains.min()), float(gains.max())],
        }
    return results


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--results", type=Path, required=True)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    clips, frames = [], []
    for row in verify(args.cache):
        c, targets = evaluate(clipfile(args.cache, row), row["clip_id"])
        print(c["clip_id"], *(f"{k} {c[k + '_psnr']:.2f}" for k in METHODS), flush=True)
        clips.append(c)
        frames.extend(targets)
    args.results.mkdir(parents=True, exist_ok=True)
    write_csv(args.results / "clips.csv", clips)
    write_csv(args.results / "frame_mse.csv", frames)
    result = json.dumps(aggregate(clips, frames), indent=2, allow_nan=False)
    (args.results / "summary.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
