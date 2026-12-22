"""Paired clip bootstrap for Parallax against the static control and Sprint."""

import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED = 20261217
DRAWS = 50_000
SCALE = 10**9  # clips.csv reports nine decimal places
CONTROLS = {"static": "frozen", "sprint": "sprint"}
FULL = ("ssim", "psnr")
METRICS = FULL + (
    "ssim_without_first",
    "psnr_without_first",
    "ssim_moving",
    "psnr_moving",
)
RETURN = ("revisit_psnr",)


def fixed(value):
    """Keep differences and ties exact to the precision of the clip table."""
    number = Decimal(value) * SCALE
    if not number.is_finite() or number != int(number) or abs(number) > 100 * SCALE:
        raise ValueError("Invalid clip score")
    return int(number)


def load(path):
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: r["clip"])
    if len(rows) != 360 or len({r["clip"] for r in rows}) != 360:
        raise ValueError("Expected 360 distinct clips")
    for row in rows:
        real = row["split"] == "real"
        if real != row["clip"].isdigit() or row["development"] not in ("0", "1"):
            raise ValueError("Unexpected clip metadata")
        if real != (int(row["revisit_count"]) > 0):
            raise ValueError("Unexpected return phase")
    return rows


def bootstrap(rows, real, rng):
    """The same clip draws apply to both controls and every metric in a stratum."""
    names = METRICS + RETURN if real else METRICS
    values = np.array(
        [
            [
                [fixed(row[f"{method}_{m}"]) for m in names]
                for method in ("real3", *CONTROLS.values())
            ]
            for row in rows
        ],
        dtype=np.int64,
    )
    diffs = values[:, :1] - values[:, 1:]
    if not real and diffs[:, 1].any():
        raise ValueError("Synthetic predictions should agree with Sprint")
    n = len(rows)
    totals = np.empty((DRAWS, len(CONTROLS), len(names)), dtype=np.int64)
    for start in range(0, DRAWS, 512):
        dest = totals[start : start + 512]
        indices = rng.integers(0, n, size=(len(dest), n))
        dest[:] = diffs[indices].sum(axis=1)
    return values, totals


def rounded(x):
    return round(float(x), 9)


def report(values, totals):
    n = len(values)
    names = METRICS + RETURN if values.shape[-1] > len(METRICS) else METRICS
    endpoints = np.quantile(totals, [0.025, 0.975], axis=0, method="linear") / (
        SCALE * n
    )
    result = {"n": n}
    for j, control in enumerate(CONTROLS):
        diff = values[:, 0] - values[:, j + 1]
        stats = {
            "wins_both_ssim_and_psnr": int(np.all(diff[:, :2] > 0, axis=1).sum()),
            "ties_both_ssim_and_psnr": int(np.all(diff[:, :2] == 0, axis=1).sum()),
            "losses_both_ssim_and_psnr": int(np.all(diff[:, :2] < 0, axis=1).sum()),
        }
        for k, m in enumerate(names):
            column = diff[:, k]
            stats[m] = {
                "parallax_mean": rounded(values[:, 0, k].sum() / (SCALE * n)),
                "control_mean": rounded(values[:, j + 1, k].sum() / (SCALE * n)),
                "mean_delta": rounded(column.sum() / (SCALE * n)),
                "ci95": [rounded(v) for v in endpoints[:, j, k]],
                "wins": int((column > 0).sum()),
                "ties": int((column == 0).sum()),
                "losses": int((column < 0).sum()),
            }
        result["vs_" + control] = stats
    return result


def analyze(path):
    rows = load(path)
    rng = np.random.Generator(np.random.PCG64(SEED))
    results = {
        "source": "clips.csv",
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "difference": "Parallax (real3) minus the named control. Static repeats the first frame.",
        "unit": "One equally weighted clip. SSIM is unitless. PSNR is in dB.",
        "interval": "Pointwise 95% paired percentile bootstrap, linear quantiles. Resample real and synthetic clips independently with replacement, preserving each stratum size.",
        "revisit": "Revisit PSNR is reported for real-only splits.",
        "draws": DRAWS,
        "rng": "PCG64",
        "seed": SEED,
        "groups": {},
    }
    groups = results["groups"]
    for excluded, counts in ((False, (164, 196)), (True, (152, 184))):
        suffix = "_outside_development" if excluded else ""
        for split, size in zip(("real", "synthetic"), counts, strict=True):
            part = [
                r
                for r in rows
                if r["split"] == split and (not excluded or r["development"] == "0")
            ]
            if len(part) != size:
                raise ValueError("Unexpected stratum size for " + split + suffix)
            values, totals = bootstrap(part, split == "real", rng)
            groups[split + suffix] = report(values, totals)
            if split == "real":
                real_values = values[:, :, : len(METRICS)]
                real_totals = totals[:, :, : len(METRICS)]
            else:
                # Preserve the original clip proportions in each pooled draw.
                joint = np.concatenate([real_values, values], axis=0)
                groups["outside_development" if excluded else "all"] = report(
                    joint, real_totals + totals
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=HERE / "scores")
    parser.add_argument(
        "--check", action="store_true", help="Recompute and compare without writing"
    )
    args = parser.parse_args()
    result = analyze(args.scores / "clips.csv")
    output = args.scores / "paired.json"
    if args.check:
        if json.loads(output.read_text()) != result:
            raise ValueError("Paired bootstrap results differ")
        print("Verified paired bootstrap results.")
    else:
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for group, data in result["groups"].items():
        for control in CONTROLS:
            pair = data["vs_" + control]
            print(
                group,
                data["n"],
                "vs",
                control,
                "won both",
                pair["wins_both_ssim_and_psnr"],
            )
            for metric in FULL + RETURN:
                if metric not in pair:
                    continue
                row = pair[metric]
                print(
                    " ",
                    metric,
                    row["mean_delta"],
                    row["ci95"],
                    "W/T/L",
                    row["wins"],
                    row["ties"],
                    row["losses"],
                )


if __name__ == "__main__":
    main()
