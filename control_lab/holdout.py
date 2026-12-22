"""One attempt per grip plan on each of 1,000 previously untried stress seeds."""

import csv, json
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
from trials import config
from studio_engine import simulate


def pair(i):
    cfg = config(i, True)
    assert 200001 <= cfg["seed"] <= 201000
    result = cfg.copy()
    for plan in ["standard", "firm"]:
        score = simulate(dict(cfg, grip=plan), None, render=False)
        for key in [
            "success",
            "reason",
            "max_lift",
            "goal_error",
            "duration",
            "peak_force",
        ]:
            result[plan + "_" + key] = score[key]
    return result


def summary(rows):
    assert [int(r["seed"]) for r in rows] == list(range(200001, 201001))
    success = lambda r, m: str(r[m + "_success"]) == "True"
    passes = {
        m: {int(r["seed"]) for r in rows if success(r, m)} for m in ["standard", "firm"]
    }
    a, b = passes.values()
    return dict(
        pairs=len(rows),
        standard=len(a),
        firm=len(b),
        recovered=len(b - a),
        regressed=len(a - b),
        failed_firm=sorted(set(range(200001, 201001)) - b),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(pair, range(100000, 101000), chunksize=4):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    with (args.out / "heldout.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    with (args.out / "heldout.csv").open() as f:
        result = summary(list(csv.DictReader(f)))
    assert result == summary(rows)
    print(result)
    (args.out / "heldout.json").write_text(json.dumps(result, indent=2) + "\n")
