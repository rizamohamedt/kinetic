"""Compare filtering demonstrations and using every observed action, in MuJoCo.

The only source data are the existing selected scripted gains. All training
demonstrations and all evaluation trajectories are generated from scratch.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

import mujoco as mj
import numpy as np

from .. import mobile
from ..common import FPS, advance
from ..rover_rl import policy, sensitivity

TRAIN = range(910_000, 910_100)
TEST = range(920_000, 920_200)
SUBSET_SEED = 930_000
NEIGHBORS = 32
DISTANCE_SCALE = 0.25  # metres per unit, with bearings in radians
SOURCES = ("original", "tuned")
CLONES = ("raw", "passed_only", "random_subset")
METHODS = ("replay", *CLONES, *SOURCES)


def tuned_gains():
    """Use the prior standard-route selection, without looking at any new route."""
    path = Path(sensitivity.__file__).parent / "results" / "sweep.csv"
    with path.open(newline="") as f:
        (winner,) = (row for row in csv.DictReader(f) if int(row["selected"]))
    return tuple(
        float(winner[k])
        for k in ("max_speed_m_s", "max_yaw_rad_s", "distance_gain", "bearing_gain")
    )


def demonstrations(model, meta, gains):
    original = mobile.rollout(model, meta)
    # Same substitution as the original gain sweep. This study runs serially.
    with patch.object(policy, "act", sensitivity.feedback):
        tuned = policy.rollout(model, meta, gains)
    return {"original": original, "tuned": tuned}


def training_pairs(buf):
    """Read only the active, applied commands and their *current* observations."""
    active = buf["phase"][:-1] < 3
    delta = (buf["target"][:-1, :2] - buf["achieved"][:-1, :2])[active]
    angle = np.arctan2(delta[:, 1], delta[:, 0]) - buf["heading"][:-1][active]
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    distance = np.linalg.norm(delta, axis=1) / DISTANCE_SCALE
    wheels = buf["action"][:-1][active].copy()
    wheels[angle < 0] = wheels[angle < 0, ::-1]
    return np.column_stack((distance, np.abs(angle), wheels))


class Clone:
    """Memory-based regression of both wheel commands in a mirrored frame."""

    def __init__(self, pairs):
        self.distance, self.angle, self.left, self.right = np.vstack(pairs).T.copy()
        if len(self.angle) < NEIGHBORS:
            raise ValueError("Insufficient demonstration samples")

    def __call__(self, distance, bearing, velocity, yaw_rate):
        # Neither demonstrator uses velocity or yaw rate. Mirror right turns so
        # each example can also teach its reflected action on the other side.
        squared = (self.distance - distance / DISTANCE_SCALE) ** 2
        squared += (self.angle - abs(bearing)) ** 2
        idx = np.argpartition(squared, NEIGHBORS - 1)[:NEIGHBORS]
        cutoff = squared[idx[-1]]
        ties = np.flatnonzero(squared == cutoff)
        if len(ties) > 1:
            # Identical initial observations from both teachers can straddle
            # the cutoff. Divide remaining votes equally across that boundary.
            idx = idx[squared[idx] < cutoff]
            fraction = (NEIGHBORS - len(idx)) / len(ties)
            command = tuple(
                (wheel[idx].sum() + fraction * wheel[ties].sum()) / NEIGHBORS
                for wheel in (self.left, self.right)
            )
        else:
            command = self.left[idx].mean(), self.right[idx].mean()
        return command[::-1] if bearing < 0 else command


def clone_rollout(model, meta, clone):
    with patch.object(policy, "act", Clone.__call__):
        return policy.rollout(model, meta, clone)


def replay(model, meta, commands):
    """Sequence fixed before testing. Evaluate phases after the last physics step."""
    n = 6 * FPS + 1
    if commands.shape != (n - 1, 2):
        raise ValueError("Expected 120 pairs of wheel speeds")
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    xy = np.empty((n, 2))
    speed = np.empty(n)
    for i in range(n):
        xy[i] = data.qpos[:2]
        speed[i] = np.linalg.norm(data.qvel[:2])
        if i < n - 1:
            advance(model, data, commands[i], mobile.INTERPOLATE)

    achieved = np.column_stack((xy, np.zeros(n)))
    error = np.linalg.norm(achieved[:, None] - np.asarray(meta["points"]), axis=2)
    phases = np.empty(n, dtype=np.uint8)
    phase = 0
    for i, distances in enumerate(error):
        if phase < 2 and distances[phase] < 0.084:
            phase += 1
        if phase == 2 and distances[2] < 0.015:
            phase = 3
        phases[i] = phase
    clear = np.linalg.norm(xy - meta["obstacle"], axis=1)
    return {
        "achieved": achieved,
        "phase": phases,
        "speed": speed,
        "waypoint_error": error,
        "clearance": clear - mobile.OBSTACLE - mobile.FOOTPRINT,
    }


def result(seed, method, buf):
    outcome = mobile.evaluate(buf)
    return {
        "seed": seed,
        "method": method,
        "passed": int(outcome["success"]),
        "miss_m": float(buf["waypoint_error"][-1, 2]),
        "peak_m_s": float(max(buf["speed"])),
        **{key: int(value) for key, value in outcome["checks"].items()},
    }


def train(gains):
    logs, samples = [], []
    for seed in TRAIN:
        model, meta = policy.scene(seed, "hairpin")
        for method, buf in demonstrations(model, meta, gains).items():
            if seed == TRAIN.start and method == "tuned":
                fixed = buf["action"][:-1].copy()
            pairs = training_pairs(buf)
            samples.append(pairs)
            logs.append(dict(result(seed, method, buf), examples=len(pairs)))
    kept = [i for i, row in enumerate(logs) if row["passed"]]
    matched = np.random.default_rng(SUBSET_SEED).choice(
        len(logs), size=len(kept), replace=False
    )
    for i, row in enumerate(logs):
        row["random_subset"] = int(i in matched)
    clones = {
        "raw": Clone(samples),
        "passed_only": Clone([samples[i] for i in kept]),
        "random_subset": Clone([samples[i] for i in sorted(matched)]),
    }
    return logs, fixed, clones


def evaluate(gains, fixed, clones):
    trials = []
    for seed in TEST:
        model, meta = policy.scene(seed, "hairpin")
        trials.append(result(seed, "replay", replay(model, meta, fixed)))
        for label, clone in clones.items():
            trials.append(result(seed, label, clone_rollout(model, meta, clone)))
        for label, buf in demonstrations(model, meta, gains).items():
            trials.append(result(seed, label, buf))
    return trials


def summarize(logs, trials):
    info = {"training": {}, "held_out": {}}
    for name, flag in zip(CLONES, (None, "passed", "random_subset"), strict=True):
        keep = [r for r in logs if not flag or int(r[flag])]
        info["training"][name] = {
            "episodes": len(keep),
            "examples": sum(int(r["examples"]) for r in keep),
            "by_source": {
                key: sum(r["method"] == key for r in keep) for key in SOURCES
            },
        }
    for name in METHODS:
        rows = [r for r in trials if r["method"] == name]
        info["held_out"][name] = {
            "successes": sum(int(r["passed"]) for r in rows),
            "trials": len(rows),
            "median_miss_m": median(float(r["miss_m"]) for r in rows),
            "mean_peak_m_s": math.fsum(float(r["peak_m_s"]) for r in rows) / len(rows),
        }
    return info


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    gains = tuned_gains()
    logs, fixed, clones = train(gains)
    write_csv(out / "demonstrations.csv", logs)
    print("Finished training. Evaluating all six methods.", flush=True)
    trials = evaluate(gains, fixed, clones)
    write_csv(out / "trials.csv", trials)
    summary = json.dumps(summarize(logs, trials), indent=2, allow_nan=False)
    (out / "summary.json").write_text(summary + "\n")
    print(summary)


if __name__ == "__main__":
    main()
