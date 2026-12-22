"""Recompute all summary values from the supplied per-frame scores, offline."""

import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

import download


def read(name):
    with (Path(__file__).resolve().parent / "scores" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    syn, real, _ = download.files()
    truth = {Path(x[0]).stem: "real" for x in real}
    truth.update({Path(x[0]).stem: "synthetic" for x in syn})
    by_clip = defaultdict(list)
    for row in read("frame_metrics"):
        by_clip[row["clip"]].append(row)
    assert len(truth) == 360 and set(by_clip) == set(truth)
    clips = read("clips")
    assert len(clips) == 360 and {r["clip"] for r in clips} == set(truth)
    for c in clips:
        name = c["clip"]
        assert c["split"] == truth[name]
        rows = by_clip[name]
        assert [int(r["frame0_based"]) for r in rows] == list(range(81))
        for col in rows[0]:
            if col in ("clip", "frame0_based"):
                continue
            scores = [float(r[col]) for r in rows]
            assert all(math.isfinite(x) for x in scores)
            assert abs(scores[0] - (99 if col.endswith("_psnr") else 1)) < 1e-5
            for start, suffix in [(0, ""), (1, "_without_first")]:
                assert (
                    abs(statistics.fmean(scores[start:]) - float(c[col + suffix]))
                    < 0.0000501
                ), (name, col)
    # Extra sensitivity check. Each clip is still weighted equally.
    flags = read("starting_pose")
    assert len(flags) == 360
    moved = []
    for row in flags:
        same = set(map(int, row["frame0_based_at_start"].split()))
        assert 0 in same and len(same) < 81
        clip = by_clip[row["clip"]]
        left = [f for j, f in enumerate(clip) if j not in same]
        for j, frame in enumerate(clip):
            base = "frozen" if j in same else "bands"
            for m in ("psnr", "ssim"):
                assert frame["pose_" + m] == frame[base + "_" + m]
        moved.append(
            [
                round(statistics.fmean(float(f["pose_" + m]) for f in left), 4)
                for m in ("psnr", "ssim")
            ]
        )
    print(
        "Excluding every starting pose, PSNR and SSIM",
        *[statistics.fmean(v) for v in zip(*moved)],
    )
    summary = read("summary")
    assert len(summary) == 18
    for s in summary:
        subset = [c for c in clips if s["split"] == "all" or s["split"] == c["split"]]
        assert len(subset) == int(s["n"])
        for field in ("psnr", "ssim", "psnr_without_first", "ssim_without_first"):
            value = statistics.fmean(
                float(c[s["method"] + "_" + field]) for c in subset
            )
            assert abs(value - float(s[field])) < 0.000000051
        if s["split"] == "all":
            print(s["method"], s["psnr"], s["ssim"])
    print("Verified 360 clips, 29,160 frame pairs per method and all 18 summary rows.")


if __name__ == "__main__":
    main()
