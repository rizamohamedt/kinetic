"""Recalculate public summary scores from the bundled frame CSV, offline.

This independent standard-library check verifies aggregation and coverage.
It cannot verify decoding or model execution without the source recordings.
"""

import csv
import hashlib
import io
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from split import DEV_DAYS

ROOT = Path(__file__).resolve().parent
METHODS = ("static", "blur", "rotation", "planes", "table", "workstation")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check(a, b, label):
    require(math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-10), label)


def db(mse):
    return 10 * math.log10(255**2 / mse)


def main():
    scores = ROOT / "results"
    summary = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    labels = read_csv(scores / "clips.csv")
    ranges = read_csv(ROOT / "ranges.csv")
    rows = read_csv(scores / "frame_mse.csv")
    # Recreate the original pilot CSV from the eight unchanged columns.
    out = io.StringIO(newline="")
    writer = csv.DictWriter(
        out,
        fieldnames=[
            "clip_id",
            "frame",
            "elapsed_ns",
            "pose_age_ns",
            "static_mse",
            "blur_mse",
            "rotation_mse",
            "planes_mse",
        ],
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows)
    digest = hashlib.sha256(out.getvalue().encode("utf-8")).hexdigest()
    require(
        digest == "4b208b5e6b4d26c8c94480b9e6fddcf3969cb6e088103d0527461ee2ad083fa5",
        "prior pilot frame IDs, times or control scores changed",
    )
    require(len(rows) == summary["frames"] == 2400, "unexpected total frames")
    require(len(labels) == summary["clips"] == 30, "unexpected total clips")
    require(len(ranges) == 150, "unexpected total ranges")
    selected = {c["clip_id"] for c in labels}
    require(
        len(selected) == 30 and {r["clip_id"] for r in ranges} == selected, "selection"
    )
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["clip_id"]].append(r)
    require(set(grouped) == selected, "mismatched frame ids")
    for c in labels:
        seq = grouped[c["clip_id"]]
        require([int(r["frame"]) for r in seq] == list(range(1, 81)), "frame sequence")
        for method in METHODS:
            z = [float(r[method + "_mse"]) for r in seq]
            require(all(0 < m <= 255**2 for m in z), "MSE range")
            check(statistics.mean(z), c[method + "_mse"], "clip MSE")
            check(db(statistics.mean(z)), c[method + "_psnr"], "clip PSNR")
            check(statistics.mean(map(db, z)), c[method + "_frame_psnr"], "frame PSNR")
    print("30 clips, 2,400 future images. Verified against frame_mse.csv.")
    print("Method       RGB MSE    pooled dB    frame dB    delta dB    vs. static")
    base = statistics.mean(float(r["static_mse"]) for r in rows)
    for method in METHODS:
        result = summary["methods"][method]
        z = [float(r[method + "_mse"]) for r in rows]
        pooled = statistics.mean(z)
        check(pooled, result["mse"], "pooled MSE")
        check(db(pooled), result["pooled_psnr"], "pooled PSNR")
        check(statistics.mean(map(db, z)), result["mean_frame_psnr"], "mean frame PSNR")
        check(base / pooled, result["static_mse_divided_by_method"], "error ratio")
        delta = db(pooled) - db(base)
        check(delta, result["pooled_gain_db"], "gain")
        wins = sum(float(c[method + "_mse"]) < float(c["static_mse"]) for c in labels)
        require(wins == result["lower_mse_clips"], "clip wins")
        average = statistics.mean(map(db, z))
        print(
            f"{method:12} {pooled:9.2f} {db(pooled):11.3f} {average:11.3f} {delta:11.3f} {wins:8}/30"
        )

    for name, n in (("development", 6), ("reserve", 24)):
        subset = [
            r
            for r in labels
            if (r["station_day"] in DEV_DAYS) == (name == "development")
        ]
        require(
            len(subset) == n and all(c["split"] == name for c in subset),
            "split coverage",
        )
        records = [r for c in subset for r in grouped[c["clip_id"]]]
        ref = summary["splits"][name]["methods"]
        for method in METHODS:
            scores = [float(r[method + "_mse"]) for r in records]
            check(statistics.mean(scores), ref[method]["mse"], "split mean")
            check(
                db(statistics.mean(scores)),
                ref[method]["pooled_psnr"],
                "split pooled dB",
            )
            check(
                statistics.mean(map(db, scores)),
                ref[method]["mean_frame_psnr"],
                "split frame dB",
            )
        gain = ref["workstation"]["pooled_psnr"] - ref["static"]["pooled_psnr"]
        check(gain, ref["workstation"]["pooled_gain_db"], "split gain")
        print(f"{name}, {n} clips, workstation change {gain:+.3f} dB")

    # Paired diagnostic only. All selected clips remain in the main result.
    for criterion, valid in (
        ("No pose gap above 100 ms", [r for r in labels if int(r["over_100ms"]) == 0]),
        (
            "Exact pose timestamps throughout",
            [
                r
                for r in labels
                if int(r["before_tracking"]) == 0 and int(r["held_poses"]) == 0
            ],
        ),
    ):
        if valid:
            a = statistics.mean(float(c["static_mse"]) for c in valid)
            b = statistics.mean(float(c["workstation_mse"]) for c in valid)
            print(
                f"{criterion}, {len(valid)} clips, workstation change {db(b) - db(a):+.3f} dB"
            )


if __name__ == "__main__":
    main()
