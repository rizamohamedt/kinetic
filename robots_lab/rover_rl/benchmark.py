"""Paired, six-second rover episodes on fixed unseen routes."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean, median

import numpy as np

from .. import mobile
from ..common import FPS
from . import policy as p

RUNS = (97, 98, 99)
MARKS = ("markers", "clearance", "docked", "stopped")
HERE = Path(__file__).resolve().parent


def load(directory):
    """Select by mean return on validation seeds before generating any tests."""
    data = [
        json.loads((directory / f"run{i}" / "checkpoint.json").read_text())
        for i in RUNS
    ]
    chosen = max(data, key=lambda r: r["validation_return"])
    weights = {"stock": None, "initial": chosen["initial"]}
    weights.update({f"ars{r['seed']}": r["weights"] for r in data})
    return weights, f"ars{chosen['seed']}"


def attempt(job):
    task, seed, policies = job
    m, meta = p.scene(seed, task)
    rows = []
    for label, weights in policies.items():
        buf = (
            mobile.rollout(m, meta) if weights is None else p.rollout(m, meta, weights)
        )
        result = mobile.evaluate(buf)
        checks = result["checks"]
        moving = np.flatnonzero((buf["phase"] != 3) | (buf["speed"] >= 0.03))
        park_s = (int(moving[-1]) + 1) / FPS if result["success"] else None
        rows.append(
            dict(
                task=task,
                seed=seed,
                policy=label,
                passed=int(result["success"]),
                **{key: int(checks[key]) for key in MARKS},
                parked_s=park_s,
                **{key: round(value, 7) for key, value in result["metrics"].items()},
                peak_speed_m_s=round(float(max(buf["speed"])), 7),
                peak_cmd_rad_s=round(float(np.max(np.abs(buf["action"]))), 7),
                rms_cmd_rad_s=round(float(np.mean(buf["action"][:-1] ** 2) ** 0.5), 7),
            )
        )
    return rows


def summary(rows, chosen):
    labels = ["stock", "initial"] + [f"ars{i}" for i in RUNS]
    out = {"selected": chosen, "tasks": {}}
    gen = np.random.default_rng(20261222)
    for group in [*p.TEST, "unseen"]:
        subjects = [
            r
            for r in rows
            if (r["task"] != "standard" if group == "unseen" else r["task"] == group)
        ]
        policies = {}
        by_label = {}
        for name in labels:
            data = [r for r in subjects if r["policy"] == name]
            by_label[name] = data
            passes = [r for r in data if int(r["passed"])]
            policies[name] = {
                "n": len(data),
                "passed": len(passes),
                "failures": {key: sum(not int(r[key]) for r in data) for key in MARKS},
                "median_park_s_success": median(float(r["parked_s"]) for r in passes)
                if passes
                else None,
                "median_error_cm": round(
                    median(float(r["goal_error_cm"]) for r in data), 4
                ),
                "min_clearance_cm": min(float(r["clearance_cm"]) for r in data),
                "mean_peak_speed_m_s": round(
                    fmean(float(r["peak_speed_m_s"]) for r in data), 4
                ),
                "mean_rms_command_rad_s": round(
                    fmean(float(r["rms_cmd_rad_s"]) for r in data), 4
                ),
            }
        sign = []
        paired_time = []
        paired_clearance = []
        for a, b in zip(by_label[chosen], by_label["stock"], strict=True):
            assert a["seed"] == b["seed"] and a["task"] == b["task"]
            sign.append(int(a["passed"]) - int(b["passed"]))
            if int(a["passed"]) and int(b["passed"]):
                paired_time.append(float(a["parked_s"]) - float(b["parked_s"]))
            paired_clearance.append(float(a["clearance_cm"]) - float(b["clearance_cm"]))
        assert len(sign) == p.COUNT * (len(p.TEST) - 1 if group == "unseen" else 1)
        # Stratified paired resampling across route families.
        change = np.array(sign).reshape(-1, p.COUNT)
        bootstrap = np.stack(
            [gen.choice(delta, (10000, p.COUNT)) for delta in change]
        ).mean(axis=(0, 2))
        out["tasks"][group] = {
            "policies": policies,
            "paired": {
                "gains": sign.count(1),
                "losses": sign.count(-1),
                "difference_pp": round(100 * fmean(sign), 4),
                "interval_pp": np.round(
                    100 * np.quantile(bootstrap, [0.025, 0.975]), 4
                ).tolist(),
                "both_pass": len(paired_time),
                "mean_park_change_s": round(fmean(paired_time), 4)
                if paired_time
                else None,
                "mean_clearance_change_cm": round(fmean(paired_clearance), 4),
            },
        }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    policies, choice = load(args.models)
    print("Validation winner", choice, flush=True)
    jobs = [
        (task, first + i, policies)
        for task, first in p.TEST.items()
        for i in range(p.COUNT)
    ]
    args.out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for episode in pool.map(attempt, jobs) for r in episode]
    with (args.out / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    results = summary(rows, choice)
    (args.out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    for task, r in results["tasks"].items():
        print(
            task,
            {label: s["passed"] for label, s in r["policies"].items()},
            r["paired"],
        )


if __name__ == "__main__":
    main()
