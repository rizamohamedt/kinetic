"""Post hoc speed controls. Select stock gains using standard validation only."""

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..mobile import RADIUS, TRACK
from . import policy as p
from .benchmark import HERE, attempt, load
from .policy import act as original

# Includes the nominal controller. Only gains and speed caps may change.
GRID = list(product([0.61, 0.75, 0.90], [3.1, 5.0], [3.5, 6.0], [4.8, 8.0]))


def wheels(forward, yaw):
    return tuple(
        max(-12.0, min(12.0, (forward + sign * yaw * TRACK / 2) / RADIUS))
        for sign in (-1, 1)
    )


def capped(weights, distance, bearing, velocity, yaw_rate):
    left, right = original(weights, distance, bearing, velocity, yaw_rate)
    forward = max(-0.61, min(0.61, RADIUS * (left + right) / 2))
    yaw = max(-3.1, min(3.1, RADIUS * (right - left) / TRACK))
    return wheels(forward, yaw)


def feedback(gains, distance, bearing, velocity, yaw_rate):
    top, limit, kd, ka = gains
    speed = min(top, kd * distance) * max(0.0, math.cos(bearing)) ** 3
    yaw = max(-limit, min(limit, ka * bearing))
    return wheels(speed, yaw)


def validate(seed):
    model, meta = p.scene(seed)
    with patch.object(p, "act", feedback):
        return [p.episode_return(p.rollout(model, meta, g)) for g in GRID]


def measure(job):
    # Each worker runs one simulation at a time. Substitute just the action
    # function so the frozen benchmark and policy code stay unchanged.
    task, seed, params = job
    rows = []
    for (label, values), fn in zip(params.items(), [capped, feedback], strict=True):
        with patch.object(p, "act", fn):
            rows.extend(attempt((task, seed, {label: values})))
    return rows


def write(path, rows):
    with path.open("w", newline="") as f:
        log = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        log.writeheader()
        log.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    weights, choice = load(args.models)
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        scores = np.mean(list(pool.map(validate, range(p.VALID, p.VALID + 24))), axis=0)
        best = int(np.argmax(scores))
        gains = GRID[best]
        write(
            args.out / "sweep.csv",
            [
                {
                    "max_speed_m_s": g[0],
                    "max_yaw_rad_s": g[1],
                    "distance_gain": g[2],
                    "bearing_gain": g[3],
                    "validation_return": float(scores[i]),
                    "selected": int(i == best),
                }
                for i, g in enumerate(GRID)
            ],
        )
        print("Best validation gains", gains, flush=True)
        params = {"capped_" + choice: weights[choice], "tuned_stock": gains}
        jobs = [
            (task, start + i, params)
            for task, start in p.TEST.items()
            for i in range(p.COUNT)
        ]
        rows = [r for pair in pool.map(measure, jobs) for r in pair]
    write(args.out / "sensitivity.csv", rows)
    for task in p.TEST:
        for label in params:
            data = [r for r in rows if r["task"] == task and r["policy"] == label]
            print(task, label, sum(r["passed"] for r in data), "/", len(data))
