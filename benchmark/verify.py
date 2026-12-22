"""Offline audit. Verify every score aggregation without data or model downloads."""

import collections
import csv
import json
from pathlib import Path
import math
from statistics import fmean
import download

ROOT = Path(__file__).resolve().parent / "scores"


def read(name):
    with (ROOT / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def close(a, b, places=4):
    assert math.isfinite(float(a)) and abs(float(a) - float(b)) <= 0.5001 * 10 ** (
        -places
    ), (a, b)


def verify():
    s, r, _ = download.files()
    truth = {Path(p[0]).stem: "real" for p in r}
    truth.update({Path(p[0]).stem: "synthetic" for p in s})
    dev = {Path(p[0]).stem for p in s[:12] + r[:12]}
    assert len(dev) == 24 and len(truth) == 360
    clips = read("clips")
    meta = {c["clip"]: c for c in clips}
    assert len(clips) == 360 and set(truth) == set(meta)
    for k, c in meta.items():
        assert truth[k] == c["split"] and int(c["development"]) == (k in dev)
    for scale in ("native", "display"):
        native = scale == "native"
        rows = read("frame_metrics" if native else "display_frames")
        idx = "frame0_based" if native else "frame"
        by = collections.defaultdict(list)
        for x in rows:
            by[x["clip"]].append(x)
        assert set(by) == set(truth) and len(rows) == 29160
        summary = read("summary" if native else "display_summary")
        names = [p["method"] for p in summary if p["split"] == "all"]
        assert len(set(names)) == len(names)
        assert len(names) == (11 if native else 4)
        computed = {}
        for key, frames in by.items():
            ref = meta[key]
            assert [int(f[idx]) for f in frames] == list(range(81))
            if native:
                moved = [i for i, f in enumerate(frames) if f["initial_pose"] == "0"]
                assert (
                    0 not in moved and len(moved) + int(ref["initial_pose_count"]) == 81
                )
            for m in names:
                cols = {}
                for metric, first, cap in (("psnr", 99, 99), ("ssim", 1, 1.0001)):
                    v = [float(f[m + "_" + metric]) for f in frames]
                    assert all(-1.00001 <= x <= cap for x in v)
                    if native:
                        close(v[0], first, 6)
                        cols[metric + "_moving"] = fmean(v[i] for i in moved)
                    cols[metric] = fmean(v)
                    cols[metric + "_without_first"] = fmean(v[1:])
                reentry = [
                    float(f[m + "_revisit_psnr"])
                    for f in frames
                    if f[m + "_revisit_psnr"]
                ]
                assert len(reentry) == int(ref["revisit_count"])
                if key.isdigit():
                    assert 0 < len(reentry) < 81
                    cols["revisit_psnr"] = fmean(reentry)
                else:
                    assert not reentry
                for name, value in cols.items():
                    if native:
                        close(value, ref[m + "_" + name])
                    computed[key, m, name] = (
                        float(ref[m + "_" + name]) if native else round(value, 4)
                    )
        assert len(summary) == len(names) * (4 if native else 3)
        for row in summary:
            split = row["split"]
            m = row["method"]
            pool = [
                k
                for k in truth
                if split in ("all", truth[k])
                or (split == "outside_development" and k not in dev)
            ]
            assert len(pool) == int(row["n"])
            for name, value in row.items():
                if name in ("n", "method", "split") or not value:
                    continue
                close(fmean(computed[k, m, name] for k in pool), value, 7)
            if split == "all":
                print(scale, m, row["ssim"], row["psnr"])
        del rows, by
    speed = json.loads((ROOT / "speed.json").read_text())
    for m, runs in speed["timings"].items():
        assert {r["cpu_workers"] for r in runs} == {1, 6}
        assert len(set(r["check_sum"] for r in runs)) == 1
        for run in runs:
            assert run["clips"] == 360 and run["frames"] == 29160
            import statistics

            close(statistics.median(run["passes_fps"]), run["median_fps"], 6)
            close(run["median_fps"] / 15, run["throughput_ratio_to_15fps"], 6)
    from statistics import median

    timed = speed["one_clip"]
    assert timed["clip_concurrency"] == 1 and timed["cpu_workers"] == 6
    assert timed["clips"] == timed["verified_clips"] == 360 and timed["frames"] == 29160
    assert timed["check_sum"] == speed["timings"]["sprint"][0]["check_sum"]
    rate = median(timed["passes_fps"])
    for key, expected in (
        ("median_fps", rate),
        ("ms_per_clip", 81000 / rate),
        ("median_future_fps", rate * 80 / 81),
        ("throughput_ratio_to_15fps", rate / 15),
        ("equivalent_us_per_output", 1e6 / rate),
        ("ratio_to_65ms", 0.065 * rate),
    ):
        close(expected, timed[key], 6)
    hashes = read("sprint_sha256")
    assert set(row["clip"] for row in hashes) == set(truth) and len(hashes) == 360
    for h in hashes:
        assert len(bytes.fromhex(h["sprint_sha256"])) == 32
    print(
        "Verified 360 distinct clips, all per-frame reductions, both score sizes and timing medians."
    )


if __name__ == "__main__":
    verify()
