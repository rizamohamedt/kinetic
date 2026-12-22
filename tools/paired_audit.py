"""Reproduce matched comparisons from the two native 128 × 128 clip tables.

Run with Python 3.12. Redirect stdout or pass --output PATH to save JSON.
The two controls stay fixed across clips, groups and bootstrap replicates.
"""

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = "benchmark/research/scores/clips.csv"
VARIANTS = "benchmark/scores/clips.csv"
SCALE = 10**9
SCORES = ("ssim", "psnr")
RETURN = "revisit_psnr"
SEED = 20261217
DRAWS = 20_000


def units(s):
    """Use exact integer differences at the published nine-decimal precision."""
    x = Decimal(s) * SCALE
    if not x.is_finite() or abs(x) > 100 * SCALE or x != int(x):
        raise ValueError("Invalid score")
    return int(x)


def load(path):
    with path.open(newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    indexed = {r["clip"]: r for r in rows}
    if len(indexed) != 360 or len(rows) != 360 or "" in indexed:
        raise ValueError("Expected 360 unique clip identifiers")
    return indexed


def match(clips, variants):
    """Choose a single challenger by full-set SSIM, breaking ties by PSNR."""
    if clips.keys() != variants.keys():
        raise ValueError("Unequal clip sets")
    metadata = ("split", "development", "initial_pose_count", "revisit_count")
    for key, row in clips.items():
        if any(row[k] != variants[key][k] for k in metadata):
            raise ValueError("Incompatible clip metadata for " + key)
        if (row["split"] == "real") != (int(row["revisit_count"]) > 0):
            raise ValueError("Return phase mismatch")
    counts = Counter((r["split"], r["development"]) for r in clips.values())
    if counts != {
        ("real", "0"): 152,
        ("real", "1"): 12,
        ("synthetic", "0"): 184,
        ("synthetic", "1"): 12,
    }:
        raise ValueError("Unexpected release composition")
    methods = [
        key[:-5] for key in next(iter(variants.values())) if key.endswith("_ssim")
    ]
    if len(methods) != 11 or "frozen" not in methods:
        raise ValueError("Expected eleven native control methods")
    ranking = {}
    for method in methods:
        ranking[method] = {
            m: round(
                sum(units(row[method + "_" + m]) for row in variants.values())
                / (len(variants) * SCALE),
                9,
            )
            for m in SCORES
        }
    best = max(
        (m for m in methods if m != "frozen"),
        key=lambda m: (ranking[m]["ssim"], ranking[m]["psnr"], m),
    )
    for key, row in clips.items():
        for method in ("frozen", best):
            for m in (*SCORES, RETURN):
                field = method + "_" + m
                if field not in row:
                    raise ValueError(
                        "Missing high precision paired scores for " + method
                    )
                if m == RETURN and row["split"] == "synthetic":
                    if row[field] or variants[key][field]:
                        raise ValueError("Unexpected synthetic return score")
                    continue
                # The broad comparison table reports four decimal places.
                if abs(units(row[field]) - units(variants[key][field])) > 50_001:
                    raise ValueError("Reports disagree for " + key + " " + field)
    return best, ranking


def quantile(sorted_values, p):
    i = (len(sorted_values) - 1) * p
    j = math.floor(i)
    return sorted_values[j] + (i - j) * (sorted_values[math.ceil(i)] - sorted_values[j])


def bootstrap(columns, draws, rng):
    """Sample complete clip rows. Output column sums for pooling strata."""
    n = len(columns[0])
    if n == 0 or any(len(c) != n for c in columns):
        raise ValueError("Empty or unequal paired columns")
    samples = [[0] * draws for _ in columns]
    active = [(c.__getitem__, out) for c, out in zip(columns, samples) if any(c)]
    for i in range(draws):
        index = rng.choices(range(n), k=n)
        for get, out in active:
            out[i] = sum(map(get, index))
    return samples


def metric(values, control, sampled):
    delta = [a - b for a, b in zip(values, control, strict=True)]
    n = len(delta)
    scale = n * SCALE
    distribution = sorted(sampled)
    return {
        "parallax": round(sum(values) / scale, 9),
        "control": round(sum(control) / scale, 9),
        "mean_delta": round(sum(delta) / scale, 9),
        "median_delta": round(statistics.median(delta) / SCALE, 9),
        "ci95": [round(quantile(distribution, p) / scale, 9) for p in (0.025, 0.975)],
        "wins": sum(d > 0 for d in delta),
        "ties": delta.count(0),
        "losses": sum(d < 0 for d in delta),
    }


def analyze(rows, best, draws, rng):
    """For pooled results, each bootstrap draw preserves the split sizes."""
    real_only = all(r["split"] == "real" for r in rows)
    metrics = (*SCORES, RETURN) if real_only else SCORES
    controls = ("frozen", best)
    target = {m: [units(r["real3_" + m]) for r in rows] for m in metrics}
    other = {
        (c, m): [units(r[c + "_" + m]) for r in rows] for c in controls for m in metrics
    }
    deltas = {k: [x - y for x, y in zip(target[k[1]], v)] for k, v in other.items()}
    samples = {k: [0] * draws for k in deltas}
    for split in ("real", "synthetic"):
        indices = [i for i, r in enumerate(rows) if r["split"] == split]
        if not indices:
            continue
        sliced = [[column[i] for i in indices] for column in deltas.values()]
        for key, sums in zip(deltas, bootstrap(sliced, draws, rng)):
            samples[key] = [a + b for a, b in zip(samples[key], sums)]
    out = {"n": len(rows)}
    for c in controls:
        result = {m: metric(target[m], other[c, m], samples[c, m]) for m in metrics}
        pairs = list(zip(deltas[c, "ssim"], deltas[c, "psnr"]))
        wins = sum(min(a, b) > 0 for a, b in pairs)
        losses = sum(max(a, b) < 0 for a, b in pairs)
        ties = pairs.count((0, 0))
        result.update(
            wins_both=wins,
            losses_both=losses,
            ties_both=ties,
            mixed=len(rows) - wins - losses - ties,
        )
        out["vs_static" if c == "frozen" else "vs_" + c] = result
    return out


def audit(draws=DRAWS, seed=SEED):
    if draws < 2:
        raise ValueError("At least two bootstrap draws are required")
    clips, variants = (load(ROOT / path) for path in (CLIPS, VARIANTS))
    best, ranking = match(clips, variants)
    rows = [clips[k] for k in sorted(clips)]
    rng = random.Random(seed)
    groups = {}
    for suffix, subset in (
        ("", rows),
        ("_outside_development", [r for r in rows if r["development"] == "0"]),
    ):
        groups["all" if not suffix else "outside_development"] = analyze(
            subset, best, draws, rng
        )
        for split in ("real", "synthetic"):
            groups[split + suffix] = analyze(
                [r for r in subset if r["split"] == split], best, draws, rng
            )
    scenes = defaultdict(list)
    for row in rows:
        if row["split"] == "synthetic":
            scenes[row["clip"].rsplit("_", 1)[0]].append(row)
    return {
        "sources_sha256": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in (CLIPS, VARIANTS)
        },
        "comparison": "Parallax minus each fixed control. Static repeats the initial image. Each clip has equal weight, with frame zero included. PSNR is in dB.",
        "selection": "Rank the eleven native controls by full-set SSIM then PSNR using their four-decimal clip means. Keep the best nonstatic variant fixed for all comparisons using nine-decimal matched clip means.",
        "best_other": best,
        "control_means_for_selection": ranking,
        "bootstrap": {
            "draws": draws,
            "seed": seed,
            "interval": "Pointwise paired percentile 95%, linear interpolation. Sample clips with replacement within each split, keeping real and synthetic counts fixed.",
        },
        "limits": "Exploratory results. Intervals assume independent clips and condition on method selection. They do not account for shared scenes, tuning or multiple comparisons. Aggregate-only external results cannot be paired.",
        "groups": groups,
        "synthetic_scenes": {
            scene: analyze(values, best, draws, rng)
            for scene, values in sorted(scenes.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", "--out", type=Path, help="Write JSON to this file instead of stdout"
    )
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    text = json.dumps(audit(args.draws, args.seed), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
