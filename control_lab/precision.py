"""Paired fixed controllers on the two calibration blocks and a fresh seed block."""
import argparse
import csv
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import median

from studio_engine import simulate
from trials import config

PLANS = ("standard", "firm", "precision")
BLOCKS = {"standard": (100001, False), "stress": (100001, True),
          "stress2": (200001, True), "fresh": (300001, True)}


def evaluate(job):
    index, stress = job
    cfg = config(index, stress)
    row = cfg.copy()
    for mode in PLANS:
        result = simulate(dict(cfg, grip=mode), None, render=False)
        for key in ("success", "reason", "max_lift", "goal_error", "final_tilt_deg",
                    "duration", "peak_force"):
            row[f"{mode}_{key}"] = result[key]
    return row


def summarize(rows):
    success = {p: {int(r["seed"]) for r in rows if str(r[p+"_success"]) == "True"}
               for p in PLANS}
    assert len(rows) == len({int(r["seed"]) for r in rows})
    return {p: dict(n=len(rows), passed=len(success[p]),
             gains_vs_firm=len(success[p] - success["firm"]),
             losses_vs_firm=len(success["firm"] - success[p]),
             failed=[int(r["seed"]) for r in rows if int(r["seed"]) not in success[p]],
             duration_s=float(rows[0][p+"_duration"]),
             median_goal_error_mm=1000*median(float(r[p+"_goal_error"]) for r in rows))
            for p in PLANS}


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--count", type=int, default=1000)
    args = a.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    results = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for block, (first, stress) in BLOCKS.items():
            jobs = ((i+first-100001, stress) for i in range(args.count))
            rows = []
            for row in pool.map(evaluate, jobs, chunksize=5):
                rows.append(row)
                if len(rows) % 100 == 0:
                    print(block, len(rows), flush=True)
            path = args.out / f"{block}.csv"
            with path.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=rows[0])
                w.writeheader()
                w.writerows(rows)
            with path.open() as f:
                results[block] = summarize(list(csv.DictReader(f)))
            assert results[block] == summarize(rows)
            print(results[block], flush=True)
            (args.out / "summary.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    main()
