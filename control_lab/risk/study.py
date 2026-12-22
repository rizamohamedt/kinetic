"""Fit a grip screen, freeze its decisions, then simulate every test alternative."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from control_lab.precision import PLANS, evaluate
from trials import config

HISTORY = Path(__file__).resolve().parents[1] / "results" / "precision"
BLOCKS = {"stress": 100001, "stress2": 200001, "fresh": 300001}
TEST = range(1400001, 1401001)
COSTS = (1, 2, 5, 10)


def support(mass, friction):
    """Static normal force per pad in N for two equal Coulomb contacts."""
    return 9.81 * float(mass) / (2 * float(friction))


def decide(mass, friction, cutoffs):
    load = support(mass, friction)
    return {p: cutoffs[p] is not None and load >= cutoffs[p] for p in PLANS}


def history(block):
    with (HISTORY / f"{block}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    start = BLOCKS[block]
    if [int(r["seed"]) for r in rows] != list(range(start, start + 1000)):
        raise ValueError(f"Unexpected layouts in {block}")
    return rows


def failed(row, plan):
    return {"False": True, "True": False}[str(row[plan + "_success"])]


def threshold(rows, plan, cost):
    """Minimize false alarms + cost * missed failures, preferring fewer holds."""
    groups = {}
    for row in rows:
        load = support(row["mass"], row["friction"])
        groups[load] = groups.get(load, 0) + (-cost if failed(row, plan) else 1)
    best = change = 0
    cutoff = None  # No holds if no threshold improves on allowing every plan.
    for load in sorted(groups, reverse=True):
        change += groups[load]
        if change < best:
            best, cutoff = change, load
    return cutoff


def fit():
    train = history("stress") + history("stress2")
    validation = history("fresh")
    candidates = []
    for cost in COSTS:
        cutoffs = {p: threshold(train, p, cost) for p in PLANS}
        tp = fp = fn = 0
        for r in validation:
            flags = decide(r["mass"], r["friction"], cutoffs)
            for p in PLANS:
                actual = failed(r, p)
                tp += actual and flags[p]
                fp += not actual and flags[p]
                fn += actual and not flags[p]
        candidates.append(
            {
                "miss_cost": cost,
                "cutoffs_n": cutoffs,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "f2": 5 * tp / (5 * tp + fp + 4 * fn),
            }
        )
    winner = max(candidates, key=lambda c: c["f2"])
    return {
        "train_failures": {p: sum(failed(r, p) for r in train) for p in PLANS},
        "validation_candidates": candidates,
        "selected_cost": winner["miss_cost"],
        "cutoffs_n": winner["cutoffs_n"],
        "source_sha256": {
            b: hashlib.sha256((HISTORY / f"{b}.csv").read_bytes()).hexdigest()
            for b in BLOCKS
        },
    }


def forecast(seed, cutoffs):
    cfg = config(seed - 100001, True)
    flags = decide(cfg["mass"], cfg["friction"], cutoffs)
    return {
        **cfg,
        "support_n": support(cfg["mass"], cfg["friction"]),
        **{p + "_hold": flags[p] for p in PLANS},
    }


def write_csv(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    model = fit()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    predictions = [forecast(seed, model["cutoffs_n"]) for seed in TEST]
    write_csv(args.out / "predictions.csv", predictions)
    print("Frozen thresholds in N", model["cutoffs_n"], flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = ((seed - 100001, True) for seed in TEST)
        for r in pool.map(evaluate, jobs, chunksize=3):
            rows.append(
                {
                    k: v
                    for k, v in r.items()
                    if k == "seed"
                    or k.endswith(("_success", "_reason", "_goal_error", "_duration"))
                }
            )
            if len(rows) % 100 == 0:
                print(len(rows), "layouts", flush=True)
    write_csv(args.out / "outcomes.csv", rows)


if __name__ == "__main__":
    main()
