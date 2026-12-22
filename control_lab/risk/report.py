"""Verify the frozen pre-action predictions and score all simulated plans."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .study import PLANS, TEST, failed, fit, forecast


def metrics(flags, failures):
    tp = int((flags & failures).sum())
    fp = int((flags & ~failures).sum())
    fn = int((~flags & failures).sum())
    tn = int((~flags & ~failures).sum())
    n = tp + fp + fn + tn
    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "prevalence": (tp + fn) / n,
        "accuracy": (tp + tn) / n,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "held_fraction": (tp + fp) / n,
        "admitted": tn + fn,
        "admitted_success": tn / (tn + fn) if tn + fn else None,
    }


def intervals(flags, failures):
    """Resample whole layouts. All three outcomes for each seed stay together."""
    counts = np.column_stack(
        [
            x.sum(axis=1)
            for x in (
                flags & failures,
                flags & ~failures,
                ~flags & failures,
                ~flags & ~failures,
            )
        ]
    )
    rng = np.random.default_rng(371)
    parts = []
    for _ in range(50):
        idx = rng.integers(0, len(counts), (100, len(counts)))
        parts.append(counts[idx].sum(axis=1))
    tp, fp, fn, tn = np.concatenate(parts).T
    rates = {
        "accuracy": (tp + tn) / flags.size,
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
    }
    return {
        name: np.quantile(values, [0.025, 0.975]).tolist()
        for name, values in rates.items()
    }


def load(folder, name):
    with (folder / name).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["seed"]) for r in rows] != list(TEST):
        raise ValueError(f"Missing, reordered or duplicated test seeds in {name}")
    return rows


def summarize(folder):
    model = fit()
    if model != json.loads((folder / "model.json").read_text()):
        raise ValueError("Saved model differs from the development-only fit")
    predictions = load(folder, "predictions.csv")
    outcomes = load(folder, "outcomes.csv")
    for seed, row in zip(TEST, predictions):
        expected = forecast(seed, model["cutoffs_n"])
        if row != {key: str(value) for key, value in expected.items()}:
            raise ValueError(f"Frozen predictions changed at seed {seed}")
    flags = np.array([[r[p + "_hold"] == "True" for p in PLANS] for r in predictions])
    failures = np.array([[failed(r, p) for p in PLANS] for r in outcomes])
    durations = np.array([[float(r[p + "_duration"]) for p in PLANS] for r in outcomes])
    predictions_by_rule = {
        "allow_all": np.zeros_like(flags),
        "hold_all": np.ones_like(flags),
        "support": flags,
    }
    report = {}
    for rule, holds in predictions_by_rule.items():
        report[rule] = {"pooled": metrics(holds, failures)}
        for i, name in enumerate(PLANS):
            report[rule][name] = metrics(holds[:, i], failures[:, i])
    report["support_pooled_95"] = intervals(flags, failures)
    report["errors"] = [
        {
            "seed": TEST[i],
            "plan": PLANS[j],
            "error": "false_hold" if flags[i, j] else "miss",
            "reason": outcomes[i][PLANS[j] + "_reason"],
        }
        for i, j in zip(*np.where(flags != failures))
    ]

    # Route by the frozen decisions, never by the observed outcome or duration.
    if flags.all(axis=1).any():
        raise ValueError("Routing requires an available plan for every layout")
    chosen = (~flags).argmax(axis=1)
    report["routing"] = {}
    for policy, ids in [(p, np.full(len(TEST), i)) for i, p in enumerate(PLANS)] + [
        ("first_allowed", chosen)
    ]:
        index = (np.arange(len(TEST)), ids)
        passed = ~failures[index]
        report["routing"][policy] = {
            "passed": int(passed.sum()),
            "layouts": len(TEST),
            "success_rate": float(passed.mean()),
            "gains_vs_standard": int((passed & failures[:, 0]).sum()),
            "losses_vs_standard": int((~passed & ~failures[:, 0]).sum()),
            "mean_planned_seconds": round(float(durations[index].mean()), 6),
            "plan_counts": {p: int((ids == j).sum()) for j, p in enumerate(PLANS)},
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.results), indent=2, allow_nan=False))
