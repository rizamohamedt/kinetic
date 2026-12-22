"""Export the first matched test episode from each route for the web player."""

import argparse
import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .. import mobile
from ..common import FPS
from . import policy as p
from .benchmark import HERE, load
from .sensitivity import feedback


def record(buf):
    score = mobile.evaluate(buf)
    moving = np.flatnonzero((buf["phase"] != 3) | (buf["speed"] >= 0.03))
    return {
        "xy": buf["achieved"][:, :2].round(7).tolist(),
        "heading": buf["heading"].round(7).tolist(),
        "speed": buf["speed"].round(7).tolist(),
        "phase": buf["phase"].tolist(),
        "parked_s": (int(moving[-1]) + 1) / FPS if score["success"] else None,
        "passed": score["success"],
        "checks": score["checks"],
    }


def export(directory):
    policies, choice = load(directory)
    with (directory / "sweep.csv").open(newline="") as source:
        winner = max(
            csv.DictReader(source), key=lambda r: float(r["validation_return"])
        )
    gains = [
        float(winner[key])
        for key in ("max_speed_m_s", "max_yaw_rad_s", "distance_gain", "bearing_gain")
    ]
    tasks = {}
    for task, seed in p.TEST.items():
        model, meta = p.scene(seed, task)
        tasks[task] = {
            "seed": seed,
            "obstacle": meta["obstacle"],
            "points": [x[:2] for x in meta["points"]],
            "stock": record(mobile.rollout(model, meta)),
            "learned": record(p.rollout(model, meta, policies[choice])),
        }
        with patch.object(p, "act", feedback):
            tasks[task]["tuned"] = record(p.rollout(model, meta, gains))
    return {
        "fps": FPS,
        "radius": mobile.FOOTPRINT,
        "obstacle_radius": mobile.OBSTACLE,
        "selected": choice,
        "tasks": tasks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(export(args.models), separators=(",", ":"), allow_nan=False) + "\n"
    )
