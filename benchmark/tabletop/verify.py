"""Recalculate the Tabletop experiment from the recorded frame scores."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

HERE = Path(__file__).resolve().parent
SCORES = HERE / "scores"


def read(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def check(condition):
    if not condition:
        raise ValueError("Tabletop score verification failed")


def intervals(rows):
    rng = random.Random(20261217)
    for m in ("ssim", "psnr", "revisit_psnr"):
        changes = [float(r[m]) - float(r["parallax_" + m]) for r in rows]
        n = len(changes)
        estimates = sorted(sum(rng.choices(changes, k=n)) / n for _ in range(20000))
        print(
            m,
            "delta",
            round(fmean(changes), 6),
            "median",
            round(median(changes), 6),
            "95% interval",
            round(estimates[500], 6),
            round(estimates[-501], 6),
        )


def main():
    summary = json.loads((SCORES / "summary.json").read_text())
    check(
        hashlib.sha256((HERE / "tabletop.py").read_bytes()).hexdigest()
        == summary["source_sha256"]
    )
    clips = read(SCORES / "clips.csv")
    controls = {
        r["clip"]: r
        for r in read(HERE.parent / "research" / "scores" / "clips.csv")
        if r["split"] == "real"
    }
    frames = defaultdict(list)
    for frame in read(SCORES / "frames.csv"):
        frames[frame["clip"]].append(frame)
    check(len(clips) == len(controls) == 164)
    check(set(controls) == set(frames) == {row["clip"] for row in clips})
    for clip in clips:
        key = clip["clip"]
        ref = controls[key]
        check(clip["development"] == ref["development"])
        check(len(bytes.fromhex(clip["pixel_sha256"])) == 32)
        table = frames[key]
        check([int(f["frame0_based"]) for f in table] == list(range(81)))
        check(float(table[0]["psnr"]) == 99 and float(table[0]["ssim"]) == 1)
        check(
            [bool(f["revisit_psnr"]) for f in table]
            == [i >= 81 - int(ref["revisit_count"]) for i in range(81)]
        )
        for m in (
            "ssim",
            "psnr",
            "revisit_psnr",
            "ssim_without_first",
            "psnr_without_first",
        ):
            field = m.removesuffix("_without_first")
            selected = table if m == field else table[1:]
            values = [float(r[field]) for r in selected if r[field]]
            check(fmean(values) == float(clip[m]))
            check(float(ref["real3_" + m]) == float(clip["parallax_" + m]))
    for group, dev, n in (
        ("real", "", 164),
        ("real_development", "1", 12),
        ("real_outside_development", "0", 152),
    ):
        subset = [r for r in clips if not dev or r["development"] == dev]
        result = summary[group]
        check(len(subset) == result["n"] == n)
        for m in (
            "ssim",
            "psnr",
            "revisit_psnr",
            "ssim_without_first",
            "psnr_without_first",
        ):
            delta = [float(r[m]) - float(r["parallax_" + m]) for r in subset]
            check(result[m]["mean"] == round(fmean(float(r[m]) for r in subset), 9))
            check(result[m]["delta"] == round(fmean(delta), 9))
            check(result[m]["wins"] == sum(d > 5e-10 for d in delta))
            check(result[m]["ties"] == sum(abs(d) <= 5e-10 for d in delta))
            check(result[m]["losses"] == sum(d < -5e-10 for d in delta))
        if dev != "1":
            print(group, n)
            intervals(subset)
    print("Verified 13,284 frame records and all 164 paired clip means.")


if __name__ == "__main__":
    main()
