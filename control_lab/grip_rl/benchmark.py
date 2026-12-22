"""Freeze by validation reward, then score all policies on paired MuJoCo tasks."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

import numpy as np

from .env import TESTS, rollout, setup

HERE = Path(__file__).resolve().parent
COUNT = 100
REFERENCE = ("standard", "firm", "precision", "analytic", "initial", "no_feedback")


def group(job):
    task, seed, checkpoint = job
    weights = checkpoint["selected"]["weights"]
    policies = {name: weights for name in REFERENCE}
    policies.update({f"run{r['seed']}": r["weights"] for r in checkpoint["runs"]})
    env = setup(task, seed, "firm")
    cfg, _, _, _, estimate, _ = env
    records = []
    selected = "run" + str(checkpoint["selected"]["seed"])
    for name, w in policies.items():
        scene = (
            env if name not in ("precision", "standard") else setup(task, seed, name)
        )
        mode = "rl" if name.startswith("run") else name
        r, commands, _data = rollout(scene, mode, w, record=True)
        records.append(
            dict(
                task=task,
                seed=seed,
                policy=name,
                passed=int(r["success"]),
                mean_pad_n=r["mean_pad_n"],
                peak_n=r["peak_force"],
                duration_s=r["duration"],
                reward=r["reward"],
                goal_error_mm=1000 * r["goal_error"],
                reason=r["reason"],
                closing_mm=r["closing_mm"],
                min_open_mm=r["min_open_mm"],
                mass_kg=cfg["mass"],
                friction=cfg["friction"],
                estimated_n=estimate,
                target=cfg["object"],
                goal=cfg["goal"],
                direction=cfg["direction"],
                distractors=cfg["distractors"],
                command_sha256=hashlib.sha256(commands[0].tobytes()).hexdigest(),
                **{k: int(v) for k, v in r["checks"].items()},
            )
        )
    records.append(
        dict(next(x for x in records if x["policy"] == selected), policy="rl")
    )
    return records


def summarize(rows):
    rng = np.random.default_rng(22122026)
    by_key = {(r["task"], int(r["seed"]), r["policy"]): r for r in rows}
    labels = (*REFERENCE, "run11", "run22", "run33", "rl")
    if len(rows) != len(by_key) or len(rows) != len(labels) * COUNT * len(TESTS):
        raise ValueError("Incorrect cohort")
    result = {}
    for block in (*TESTS, "unseen"):
        keys = [
            (t, s + i)
            for t, s in TESTS.items()
            if t == block or (block == "unseen" and t != "new_layout")
            for i in range(COUNT)
        ]

        def pulls(label, keys=keys):
            return [by_key[t, s, label] for t, s in keys]

        learned = pulls("rl")
        stats = {}

        def interval(values):
            if not values:
                return None
            data = np.array(values)
            return np.quantile(
                data[rng.integers(len(data), size=(10000, len(data)))].mean(1),
                [0.025, 0.975],
            ).tolist()

        for label in labels:
            vals = pulls(label)
            success = [int(r["passed"]) for r in vals]
            good = [r for r in vals if int(r["passed"])]
            pairs = [
                (r, p)
                for r, p in zip(learned, vals)
                if int(r["passed"]) and int(p["passed"])
            ]
            diff = [int(r["passed"]) - int(p["passed"]) for r, p in zip(learned, vals)]
            load = [float(r["mean_pad_n"]) - float(p["mean_pad_n"]) for r, p in pairs]
            stats[label] = {
                "n": len(vals),
                "successes": sum(success),
                "mean_reward": fmean(float(x["reward"]) for x in vals),
                "seconds": float(vals[0]["duration_s"]),
                "wins_rl": diff.count(1),
                "losses_rl": diff.count(-1),
                "success_delta": fmean(diff),
                "success_interval": interval(diff),
                "mutual_success": len(pairs),
                "mean_n_if_success": fmean(float(r["mean_pad_n"]) for r in good)
                if good
                else None,
                "matched_rl_n": fmean(float(r["mean_pad_n"]) for r, _ in pairs)
                if pairs
                else None,
                "matched_baseline_n": fmean(float(p["mean_pad_n"]) for _, p in pairs)
                if pairs
                else None,
                "force_delta_interval": interval(load),
            }
        result[block] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=HERE / "results/policy.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    ckpt = json.loads(args.policy.read_text())
    assert ckpt["selected"] == max(ckpt["runs"], key=lambda r: r["reward"])
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = [
        (name, start + i, ckpt) for name, start in TESTS.items() for i in range(COUNT)
    ]
    path = args.out / "benchmark.csv"
    with ProcessPoolExecutor(args.workers) as pool, path.open("x", newline="") as f:
        for i, rows in enumerate(pool.map(group, jobs)):
            if i == 0:
                writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            if (i + 1) % 25 == 0:
                f.flush()
                print(i + 1, "of", len(jobs), flush=True)
    with path.open() as f:
        report = summarize(list(csv.DictReader(f)))
    (args.out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for task, group_stats in report.items():
        print(task, {k: v["successes"] for k, v in group_stats.items()})


if __name__ == "__main__":
    main()
