"""Test grip changes under friction loss, keeping object mass and commands fixed for diagnosis."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import trials
from studio_engine import engine

from .core import diagnose
from .panda import SCALE

FRICTION = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65)


def rollout(seed, mu, grip="standard"):
    config = engine.normalize(
        {
            **trials.config(seed - 100001, False),
            "mass": 0.35,
            "friction": mu,
            "grip": grip,
        }
    )
    scene = engine.describe(config)
    model, n = engine.build(config, scene, False)
    scene["physics_hz"] = n * config["fps"]
    arrays, out = engine._rollout(model, n, config, scene, False)
    return np.column_stack(
        [arrays["qpos"], arrays["objects"][:, 0, 2], arrays["force"]]
    ).astype(float), bool(out["success"])


def sweep(seed):
    ref, nominal = rollout(seed, 1.0)
    grid = {str(mu): rollout(seed, mu)[0] for mu in FRICTION}
    t = np.arange(len(ref)) / 20
    rng = np.random.default_rng(seed)
    rows = []
    firm = {}

    def test(mu):
        if mu not in firm:
            firm[mu] = rollout(seed, mu, "firm")[1]
        return firm[mu]

    for mu in FRICTION:
        raw, ok = rollout(seed, mu)
        obs = raw + rng.normal(size=raw.shape) * SCALE * 0.2
        r = diagnose(t, ref, obs, SCALE, grid)
        repaired = other = after = None
        compatible = [float(b["name"]) for b in r["branches"] if b["passed"]]
        # Intervene only if Firm succeeds for every remaining explanation.
        if not ok and compatible and all(test(v) for v in compatible):
            _, repaired = rollout(seed, mu, "firm")
            _, other = rollout(seed + 10000, mu)
            _, after = rollout(seed + 10000, mu, "firm")
        rows.append(
            [
                seed,
                mu,
                nominal,
                ok,
                r["status"],
                r["winner"],
                " ".join(map(str, compatible)),
                repaired,
                seed + 10000,
                other,
                after,
            ]
        )
    return rows


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = [r for batch in pool.map(sweep, range(770001, 770013)) for r in batch]
    with Path(sys.argv[1]).open("x") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "seed",
                "friction",
                "nominal",
                "original",
                "status",
                "estimate",
                "compatible_values",
                "firm",
                "verification_seed",
                "before",
                "after",
            ]
        )
        w.writerows(rows)
