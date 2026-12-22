"""Independent short-horizon EMG-1 pilot; metadata and metrics only."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from fetch import load_inputs
from mcap_subset import FRAMES, decode, observations
from split import DEV_DAYS
from workstation import METHODS, predict


def psnr(mse):
    """8-bit peak. A perfect image would have infinite PSNR."""
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(255.0**2 / np.asarray(mse))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate(record, sources):
    first, poses, K, ts, lag, packets = observations(sources)
    # Commit all predictions before decoding targets. This also guards
    # against accidentally replacing the input by a later key frame.
    pred = list(predict(first, poses, K, ts))
    rgb = decode(packets)
    if not np.array_equal(first, rgb[0]):
        raise RuntimeError("Initial image differs between standalone and full decode")
    if len(pred) != FRAMES - 1:
        raise RuntimeError("Wrong prediction length")
    clip = {
        k: record[k] for k in ("clip_id", "station_day", "station", "task_category")
    }
    clip.update(
        split="development" if record["station_day"] in DEV_DAYS else "reserve",
        duration_s=round((ts[-1] - ts[0]) * 1e-9, 7),
        over_100ms=int(np.count_nonzero(np.abs(lag) > 100_000_000)),
        held_poses=int(np.count_nonzero(lag > 0)),
        before_tracking=int(np.count_nonzero(lag < 0)),
        first_pose_delay_ms=float(max(0, -lag[0]) * 1e-6),
        max_pose_age_ms=float(lag.max() * 1e-6),
        max_gap_ms=round(np.diff(ts).max() * 1e-6, 6),
        max_translation_m=float(
            np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1).max()
        ),
        fx_px=float(K[0, 0]),
        fy_px=float(K[1, 1]),
        input_rgb_sha256=hashlib.sha256(first.tobytes()).hexdigest(),
    )
    frame_stats = []
    for j, out in enumerate(pred, 1):
        row = {
            "clip_id": record["clip_id"],
            "frame": j,
            "elapsed_ns": int(ts[j] - ts[0]),
            "pose_age_ns": int(lag[j]),
        }
        target = rgb[j].astype(np.float64)
        for name in METHODS:
            error = np.mean((out[name] - target) ** 2)
            row[name + "_mse"] = float(error)
        frame_stats.append(row)
    for name in METHODS:
        mse = np.array([r[name + "_mse"] for r in frame_stats])
        clip[name + "_mse"] = float(mse.mean())
        clip[name + "_psnr"] = float(psnr(mse.mean()))
        clip[name + "_frame_psnr"] = float(psnr(mse).mean())
    return clip, frame_stats


def aggregate(clips, frames):
    days = sorted({r["station_day"] for r in clips})
    result = {
        "clips": len(clips),
        "station_days": len(days),
        "stations": len({r["station"] for r in clips}),
        "frames": len(frames),
        "targets_per_clip": FRAMES - 1,
        "before_tracking": sum(r["before_tracking"] for r in clips),
        "first_pose_delay_ms": max(r["first_pose_delay_ms"] for r in clips),
        "over_100ms": sum(r["over_100ms"] for r in clips),
        "held_poses": sum(r["held_poses"] for r in clips),
        "max_pose_age_ms": max(r["max_pose_age_ms"] for r in clips),
        "categories": dict(Counter(r["task_category"] for r in clips)),
        "methods": {},
    }
    raw = np.array([[r[name + "_mse"] for name in METHODS] for r in frames])
    clip_mse = np.array([[r[name + "_mse"] for name in METHODS] for r in clips])
    day_mse = np.array(
        [clip_mse[[r["station_day"] == day for r in clips]].mean(0) for day in days]
    )
    draws = np.random.default_rng(2026).integers(len(days), size=(10000, len(days)))
    resampled = day_mse[draws].mean(1)
    for j, name in enumerate(METHODS):
        z = raw[:, j]
        improvement = 10.0 * np.log10(resampled[:, 0] / resampled[:, j])
        result["methods"][name] = {
            "mse": float(z.mean()),
            "mse_unit": float(z.mean() / 255**2),
            "pooled_psnr": float(psnr(z.mean())),
            "mean_frame_psnr": float(psnr(z).mean()),
            "mean_clip_psnr": float(psnr(clip_mse[:, j]).mean()),
            "mean_frame_gain_db": float(psnr(z).mean() - psnr(raw[:, 0]).mean()),
            "pooled_gain_over_planes_db": float(
                psnr(z.mean()) - psnr(raw[:, METHODS.index("planes")].mean())
            ),
            "clips_better_than_planes": int(
                (clip_mse[:, j] < clip_mse[:, METHODS.index("planes")]).sum()
            ),
            "pooled_gain_db": float(10.0 * np.log10(raw[:, 0].mean() / z.mean())),
            "static_mse_divided_by_method": float(raw[:, 0].mean() / z.mean()),
            "lower_mse_clips": int((clip_mse[:, j] < clip_mse[:, 0]).sum()),
            "lower_mse_days": int((day_mse[:, j] < day_mse[:, 0]).sum()),
            "station_day_bootstrap_gain_95_db": np.quantile(
                improvement, [0.025, 0.975]
            ).tolist(),
        }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--results", type=Path, required=True)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    clips, frames = [], []
    for record, files in load_inputs(args.cache):
        clip, stats = evaluate(record, files)
        clips.append(clip)
        frames.extend(stats)
        print(
            record["clip_id"],
            " ".join(f"{k} {clip[k + '_psnr']:.2f}" for k in METHODS),
            flush=True,
        )
    results = args.results
    results.mkdir(exist_ok=True, parents=True)
    summary = aggregate(clips, frames)
    summary["splits"] = {}
    for label in ("development", "reserve"):
        subset = [r for r in clips if r["split"] == label]
        ids = {r["clip_id"] for r in subset}
        targets = [r for r in frames if r["clip_id"] in ids]
        summary["splits"][label] = aggregate(subset, targets)
    write_csv(results / "clips.csv", clips)
    write_csv(results / "frame_mse.csv", frames)
    text = json.dumps(summary, indent=2, allow_nan=False)
    (results / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
