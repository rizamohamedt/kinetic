"""Reduce real per-frame results, then pair with archived scores at each size."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIELDS = ("ssim", "psnr", "revisit_psnr", "wide_ssim", "wide_psnr")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def grouped(path):
    groups = defaultdict(list)
    for row in read(path):
        if row["clip"].isdigit():
            groups[row["clip"]].append(row)
    for key, g in groups.items():
        if [int(r.get("frame", r.get("frame0_based"))) for r in g] != list(range(81)):
            raise ValueError("Expected 81 ordered frames for " + key)
    return groups


def summarize(out):
    scores = grouped(out / "frames.csv")
    wide = grouped(ROOT / "wide/scores/frame_metrics.csv")
    v1 = {
        r["clip"]: r
        for r in read(ROOT / "research/scores/clips.csv")
        if r["split"] == "real"
    }
    if len(scores) != 164 or set(scores) != set(wide) or set(scores) != set(v1):
        raise ValueError("Real clip membership changed")
    hashes = read(out / "outputs.csv")
    if [r["clip"] for r in hashes] != sorted(scores) or any(
        len(bytes.fromhex(r[k])) != 32
        for r in hashes
        for k in ("square_sha256", "wide_sha256")
    ):
        raise ValueError("Incomplete output manifest")
    rows = []
    for key, frames in sorted(scores.items()):
        ref = v1[key]
        if int(ref["revisit_count"]) != sum(bool(r["revisit_psnr"]) for r in frames):
            raise ValueError("Revisit frame count differs")
        if any(
            float(frames[0][m]) != (1 if "ssim" in m else 99)
            for m in FIELDS
            if "revisit" not in m
        ):
            raise ValueError("Frame zero mismatch")
        row = dict(clip=key, development=int(ref["development"]))
        for name in FIELDS:
            values = [float(r[name]) for r in frames if r[name] != ""]
            if not np.isfinite(values).all() or (
                "ssim" in name and max(map(abs, values)) > 1.00001
            ):
                raise ValueError("Invalid frame score")
            row[name] = fmean(values)
            if name != "revisit_psnr":
                if len(values) != 81:
                    raise ValueError("Missing score")
                row[name + "_without_first"] = fmean(values[1:])
            if name.startswith("wide_"):
                metric = name[5:]
                for label, method in [("baseline", "pose"), ("frozen", "frozen")]:
                    row["wide_" + label + "_" + metric] = fmean(
                        float(r[method + "_" + metric]) for r in wide[key]
                    )
            else:
                row["baseline_" + name] = float(ref["real3_" + name])
        rows.append(row)
    with (out / "clips.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    rng = np.random.default_rng(1217)
    result = {
        "renderer_sha256": hashlib.sha256(
            (HERE / "parallax_v2.py").read_bytes()
        ).hexdigest()
    }
    for label, flag in [("real", None), ("outside_development", 0), ("development", 1)]:
        subset = [r for r in rows if flag is None or r["development"] == flag]
        count = len(subset)
        if count != {None: 164, 0: 152, 1: 12}[flag]:
            raise ValueError("Unexpected split size")
        agg = {k: fmean(r[k] for r in subset) for k in list(rows[0])[2:]}
        draws = rng.integers(0, count, size=(20000, count))
        pair = {}
        for m in FIELDS:
            base = (
                "wide_baseline_" + m[5:] if m.startswith("wide_") else "baseline_" + m
            )
            delta = np.array([r[m] - r[base] for r in subset])
            ci = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            pair[m] = dict(
                delta=float(delta.mean()),
                wins=int((delta > 1e-9).sum()),
                ties=int((abs(delta) <= 1e-9).sum()),
                interval=ci.tolist(),
            )
        result[label] = dict(n=count, mean=agg, paired=pair)
    # Synthetic predictions are unchanged. Use the frozen FastSyn figures.
    synth = [
        r for r in read(ROOT / "research/scores/clips.csv") if r["split"] == "synthetic"
    ]
    if len(synth) != 196:
        raise ValueError("Unexpected synthetic count")
    result["all_square"] = {
        m: fmean([r[m] for r in rows] + [float(r["real3_" + m]) for r in synth])
        for m in ("ssim", "psnr", "ssim_without_first", "psnr_without_first")
    }
    (out / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result["real"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    summarize(parser.parse_args().out)
