"""Recompute the report from its frame errors offline using only Python."""

import csv
import json
import math
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parent
METHODS = ("static", "blur", "rotation", "fixed", "median", "lidar")


def read(name):
    with (BASE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def check(a, b):
    if not math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Score mismatch {a} and {b}")


def psnr(mse):
    return 10.0 * math.log10(255.0**2 / mse)


def main():
    manifest = read("manifest.csv")
    clips = read("results/clips.csv")
    frames = read("results/frame_mse.csv")
    scores = json.loads((BASE / "results/summary.json").read_text(encoding="utf-8"))
    ids = [row["clip_id"] for row in clips]
    if ids != [row["clip_id"] for row in manifest] or len(set(ids)) != 10:
        raise ValueError("Unexpected clip set")
    if len({r["episode_id"] for r in manifest}) != 10 or len(frames) != 800:
        raise ValueError("Unexpected session or frame count")
    print("Method        RGB MSE   pooled dB   frame dB   gain dB   wins/10")
    base = statistics.mean(float(r["static_mse"]) for r in frames)
    for name in METHODS:
        summary = scores["methods"][name]
        wins = 0
        z = [float(r[name + "_mse"]) for r in frames]
        pooled = statistics.mean(z)
        frame_db = statistics.mean(map(psnr, z))
        for c in clips:
            group = [r for r in frames if r["clip_id"] == c["clip_id"]]
            if [int(r["frame"]) for r in group] != list(range(1, 81)):
                raise ValueError("Incorrect scoring horizon")
            mse = statistics.mean(float(r[name + "_mse"]) for r in group)
            check(mse, c[name + "_mse"])
            check(psnr(mse), c[name + "_psnr"])
            wins += mse < float(c["static_mse"])
        check(pooled, summary["mse"])
        check(psnr(pooled), summary["pooled_psnr"])
        check(frame_db, summary["mean_frame_psnr"])
        check(wins, summary["clips_better_than_static"])
        delta = psnr(pooled) - psnr(base)
        check(delta, summary["pooled_gain_db"])
        print(
            f"{name:10} {pooled:10.2f} {psnr(pooled):10.3f} {frame_db:10.3f} {delta:9.3f} {wins:9}"
        )
    print("Verified 10 sessions, 800 future frames.")


if __name__ == "__main__":
    main()
