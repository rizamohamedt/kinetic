"""Closed-loop differential drive around a seeded column, with free-body dynamics."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .common import (
    CORAL,
    FPS,
    GOLD,
    INK,
    PALE,
    RUBBER,
    SLATE,
    TEAL,
    WHITE,
    advance,
    ball,
    base_scene,
    box,
    camera,
    compile_scene,
    cylinder,
    log,
    summarize,
    tag,
    trace,
)

RADIUS = 0.075
TRACK = 0.25
OBSTACLE = 0.145
FOOTPRINT = 0.205
INTERPOLATE = False
PHASES = ["turn away", "pass column", "approach goal", "brake"]


def build(seed):
    rng = np.random.default_rng(seed)
    side = float(rng.choice([-1, 1]))
    obstacle = rng.uniform(-0.055, 0.055, 2)
    margin = side * rng.uniform(0.465, 0.53)
    points = np.array(
        [
            [obstacle[0] - 0.28, obstacle[1] + margin, 0.0],
            [obstacle[0] + 0.28, obstacle[1] + margin, 0.0],
            [0.84, rng.uniform(-0.10, 0.10), 0.0],
        ]
    )
    start = np.array([-0.84, rng.uniform(-0.10, 0.10), 0.09])
    yaw = rng.uniform(-0.25, 0.25)
    root, world, act = base_scene(
        "mobile", "Differential drive", [0.2, -1.09, 3.47], [0.0, 0.0, 0.05], 33.0, 3.0
    )
    for sign in (-1, 1):
        box(world, [0, 0.91 * sign, 0.0001], [1.22, 0.008, 0.0001], SLATE)
        box(world, [1.22 * sign, 0, 0.0001], [0.008, 0.916, 0.0001], SLATE)
    for i in range(12):
        box(world, [(i - 5.5) * 0.195, 0, 0.00012], [0.055, 0.008, 0.0001], WHITE)
    for idx, (x, y, _) in enumerate(points):
        if idx == 2:
            cylinder(world, [x, y, 0.0005], 0.194, 0.0003, TEAL)
            cylinder(world, [x, y, 0.0009], 0.160, 0.00025, WHITE)
            cylinder(world, [x, y, 0.0013], 0.133, 0.0002, TEAL)
        else:
            cylinder(world, [x, y, 0.0005], 0.075, 0.0003, INK)
            cylinder(world, [x, y, 0.0009], 0.055, 0.00025, GOLD)
    x, y = obstacle
    cylinder(world, [x, y, 0.19], OBSTACLE, 0.19, CORAL, name="obstacle", physical=True)
    cylinder(world, [x, y, 0.331], OBSTACLE + 0.001, 0.023, WHITE)
    cylinder(world, [x, y, 0.383], OBSTACLE + 0.001, 0.003, INK)
    cylinder(world, [x, y, 0.387], OBSTACLE - 0.018, 0.002, CORAL)
    base = tag(world, "body", name="chassis", pos=start, euler=[0, 0, yaw])
    tag(base, "freejoint", name="vehicle")
    box(base, [0, 0, 0], [0.135, 0.096, 0.033], INK, mass=1.45, physical=True)
    box(base, [0, 0, 0.041], [0.131, 0.092, 0.019], TEAL, mass=0.28)
    box(base, [-0.029, 0, 0.065], [0.077, 0.073, 0.010], SLATE)
    box(base, [0.127, 0, 0.023], [0.011, 0.091, 0.017], WHITE)
    for i in range(4):
        box(base, [-0.083 + i * 0.026, 0, 0.076], [0.006, 0.049, 0.0015], INK)
    for s in (1, -1):
        ball(
            base,
            [s * 0.113, 0, -0.0635],
            0.025,
            SLATE,
            physical=True,
            mass=0.032,
            priority=2,
            friction=".008 .0001 .00001",
            solref=".006 1",
        )
        box(base, [0.139, s * 0.061, 0.028], [0.004, 0.017, 0.008], GOLD)
        box(base, [-0.135, s * 0.055, 0.037], [0.005, 0.02, 0.006], CORAL)
        name = "left" if s > 0 else "right"
        wheel = tag(base, "body", name=name, pos=[0, s * 0.125, -0.015])
        tag(
            wheel,
            "joint",
            name=name,
            type="hinge",
            axis="0 1 0",
            damping=0.002,
            armature=0.001,
        )
        cylinder(
            wheel,
            [0, 0, 0],
            RADIUS,
            0.022,
            RUBBER,
            zaxis="0 1 0",
            physical=True,
            mass=0.185,
            friction="1.6 .002 .0001",
            priority=1,
            solref=".012 1",
            solimp=".97 .995 .001",
        )
        cylinder(wheel, [0, s * 0.023, 0], 0.046, 0.002, PALE, zaxis="0 1 0")
        cylinder(wheel, [0, s * 0.026, 0], 0.020, 0.003, INK, zaxis="0 1 0")
        box(wheel, [0.031, s * 0.026, 0], [0.012, 0.002, 0.005], CORAL)
        tag(
            act,
            "velocity",
            name=name + "_speed",
            joint=name,
            kv=0.65,
            ctrlrange="-12 12",
            forcerange="-1.5 1.5",
        )
    cylinder(base, [0.060, 0, 0.089], 0.032, 0.035, INK, mass=0.06)
    cylinder(base, [0.060, 0, 0.125], 0.024, 0.003, WHITE)
    box(base, [0.08, 0, 0.106], [0.020, 0.036, 0.018], SLATE)
    cylinder(base, [0.102, 0, 0.106], 0.012, 0.004, RUBBER, zaxis="1 0 0")
    camera(base, "front", [0.11, 0, 0.106], [0.91, 0, -0.13], 75.0)
    m, xml = compile_scene(root)
    return (
        m,
        xml,
        {
            "robot": "Differential rover",
            "task": "Route around the column and park",
            "points": points.tolist(),
            "criterion": "Pass both yellow markers within 9 cm, keep at least 3 cm clearance and stop within 4 cm of the teal dock below 3 cm/s.",
            "phases": PHASES,
            "obstacle": obstacle.tolist(),
            "onboard": "front",
            "command_units": "Left and right wheel targets in rad/s",
            "measured": "Chassis center projected onto the ground and active waypoint, m",
            "interpolate": INTERPOLATE,
        },
    )


def rollout(m, meta):
    data = mj.MjData(m)
    mj.mj_forward(m, data)
    n = 6 * FPS + 1
    buf = trace(m, n)
    buf["clearance"] = np.zeros(n)
    buf["speed"] = np.zeros(n)
    buf["heading"] = np.zeros(n)
    goal = np.asarray(meta["points"])
    obstacle = np.asarray(meta["obstacle"])
    phase = 0
    for i in range(n):
        xy = data.qpos[:2]
        if phase < 2 and np.linalg.norm(goal[phase, :2] - xy) < 0.084:
            phase += 1
        target = goal[min(2, phase)]
        vector = target[:2] - xy
        dist = np.linalg.norm(vector)
        if phase == 2 and dist < 0.015:
            phase = 3
        heading = np.arctan2(data.body("chassis").xmat[3], data.body("chassis").xmat[0])
        steer = np.arctan2(vector[1], vector[0]) - heading
        error = np.arctan2(np.sin(steer), np.cos(steer))
        speed = min(0.61, 3.5 * dist) * max(0.0, np.cos(error)) ** 3
        turn = np.clip(4.8 * error, -3.1, 3.1)
        command = (speed + np.array([-1.0, 1.0]) * turn * TRACK / 2) / RADIUS
        if phase == 3:
            command[:] = 0.0
        command = np.clip(command, -12.0, 12.0)
        buf["heading"][i] = heading
        buf["speed"][i] = np.linalg.norm(data.qvel[:2])
        buf["clearance"][i] = np.linalg.norm(xy - obstacle) - OBSTACLE - FOOTPRINT
        log(m, data, buf, i, phase, command, target, [*xy, 0.0])
        if i + 1 < n:
            advance(m, data, command, INTERPOLATE)
    buf["waypoint_error"] = np.linalg.norm(
        buf["achieved"][:, None, :] - goal[None, :, :], axis=2
    )
    return buf


def evaluate(a):
    path = a["achieved"][:, :2]
    distances = a["waypoint_error"][:, :2].min(axis=0)
    error = a["waypoint_error"][-1, 2]
    checks = {
        "markers": max(distances) < 0.09 and np.all(np.isin([0, 1, 2], a["phase"])),
        "clearance": a["clearance"].min() >= 0.03,
        "docked": a["phase"][-1] == 3 and error < 0.04,
        "stopped": np.max(a["speed"][-6:]) < 0.03,
    }
    return summarize(
        checks,
        goal_error_cm=error * 100,
        clearance_cm=a["clearance"].min() * 100,
        speed_at_stop_m_s=a["speed"][-1],
        path_m=np.linalg.norm(np.diff(path, axis=0), axis=1).sum(),
        marker_1_cm=distances[0] * 100,
        marker_2_cm=distances[1] * 100,
    )
