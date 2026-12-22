"""Counterfactual control replay. No commands are sent to hardware."""

import numpy as np

import trials
from control_lab.grip import replay_inputs
from studio_engine import engine

from .core import diagnose

NAMES = [f"Joint {j + 1} (rad)" for j in range(7)] + [
    "Left jaw (m)",
    "Right jaw (m)",
    "Object height (m)",
    "Left pad (N)",
    "Right pad (N)",
]
SCALE = np.array([0.001] * 7 + [0.00025] * 3 + [0.25] * 2)
GROUPS = {"J1": slice(0, 1), "J2": slice(1, 2), "J4": slice(3, 4), "Jaws": slice(7, 9)}
GRID = {f"{key} {n * 50} ms": (key, n) for key in GROUPS for n in [3, 6, 9, 12]}


def shift(u, fault, inverse=False):
    if fault is None:
        return u.copy()
    key, n = fault
    result = u.copy()
    j = GROUPS[key]
    idx = np.clip(np.arange(len(u)) + (n if inverse else -n), 0, len(u) - 1)
    result[:, j] = u[idx, j]
    return result


class Panda:
    def __init__(self, seed):
        self.c = engine.normalize(trials.config(seed - 100001, False))
        self.scene = engine.describe(self.c)
        self.m, self.n = engine.build(self.c, self.scene, False)
        self.scene["physics_hz"] = self.n * self.c["fps"]
        self.replay = replay_inputs(self.m, engine.plan(self.m, self.scene))
        self.t = np.arange(len(self.replay["controls"])) / self.c["fps"]
        self.ref, self.ok = self.run(None)

    def run(self, fault, fix=None):
        commands = shift(self.replay["controls"], fix, True)
        delayed = shift(commands, fault)
        a, summary = engine._rollout(
            self.m,
            self.n,
            self.c,
            self.scene,
            False,
            replay={**self.replay, "controls": delayed},
        )
        return np.column_stack([a["qpos"], a["objects"][:, 0, 2], a["force"]]).astype(
            float
        ), bool(summary["success"])

    def grid(self):
        return {name: self.run(f)[0] for name, f in GRID.items()}

    def inspect(self, obs, grid):
        return diagnose(self.t, self.ref, obs, SCALE, grid)
