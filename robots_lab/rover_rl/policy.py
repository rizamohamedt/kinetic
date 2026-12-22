"""Closed-loop wheel control with a mirror-symmetric linear policy."""

from __future__ import annotations

import math

import mujoco as mj
import numpy as np

from .. import mobile
from ..common import FPS, advance, log, trace

SIZE = 8
# Disjoint environment streams. The validation stream only sees standard layouts.
TRAIN = 710_000
VALID = 790_000
TEST = {
    "standard": 810_000,
    "hairpin": 820_000,
    "cross_lane": 830_000,
    "backwards": 840_000,
}
COUNT = 100


def scene(seed, task="standard"):
    """Change the destination or starting yaw, preserving all contact geometry."""
    model, _, meta = mobile.build(seed)
    if task == "standard":
        return model, meta
    rng = np.random.default_rng(seed + 20_000_000)
    if task in ("hairpin", "cross_lane"):
        side = math.copysign(1, meta["points"][0][1])
        old = meta["points"][2]
        if task == "hairpin":
            goal = [-0.84, side * rng.uniform(0.46, 0.65), 0.0]
        else:
            goal = [0.84, -side * rng.uniform(0.38, 0.61), 0.0]
        # Move all three non-contact docking decals together with the target.
        at_goal = np.linalg.norm(model.geom_pos[:, :2] - old[:2], axis=1) < 1e-7
        assert at_goal.sum() == 3 and not model.geom_contype[at_goal].any()
        model.geom_pos[at_goal, :2] = goal[:2]
        meta["points"][2] = goal
    elif task == "backwards":
        yaw = math.pi + rng.uniform(-0.25, 0.25)
        model.qpos0[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    else:
        raise ValueError("Unknown task")
    return model, meta


def act(weights, distance, bearing, velocity, yaw_rate):
    """Wheel speeds in rad/s, with shared even and opposite odd terms."""
    a, b, c, d, e, f, g, h = weights
    r = min(1.0, 4.0 * distance)
    cos = math.cos(bearing)
    drive = a * r + b * r * cos + c * (cos - 1) + d * velocity
    turn = (
        e * bearing
        + f * math.sin(bearing)
        + g * yaw_rate * 0.25
        + h * math.tanh(4 * bearing)
    )
    return (
        max(-12.0, min(12.0, 6 * (drive - turn))),
        max(-12.0, min(12.0, 6 * (drive + turn))),
    )


def rollout(model, meta, weights):
    """Original waypoint sequencing, braking latch, physics and evaluation."""
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    n = 6 * FPS + 1
    buf = trace(model, n)
    buf["clearance"] = np.zeros(n)
    buf["speed"] = np.zeros(n)
    buf["heading"] = np.zeros(n)
    goal = np.asarray(meta["points"])
    ox, oy = meta["obstacle"]
    phase = 0
    chassis = data.body("chassis")
    for i in range(n):
        x, y = data.qpos[:2]
        if phase < 2 and math.hypot(goal[phase, 0] - x, goal[phase, 1] - y) < 0.084:
            phase += 1
        target = goal[min(phase, 2)]
        dx, dy = target[0] - x, target[1] - y
        dist = math.hypot(dx, dy)
        if phase == 2 and dist < 0.015:
            phase = 3
        heading = math.atan2(chassis.xmat[3], chassis.xmat[0])
        steer = math.atan2(dy, dx) - heading
        error = math.atan2(math.sin(steer), math.cos(steer))
        speed = math.hypot(data.qvel[0], data.qvel[1])
        if phase == 3:
            command = (0.0, 0.0)
        else:
            velocity = data.qvel[0] * math.cos(heading) + data.qvel[1] * math.sin(
                heading
            )
            command = act(weights, dist, error, velocity, data.qvel[5])
        buf["heading"][i] = heading
        buf["speed"][i] = speed
        buf["clearance"][i] = (
            math.hypot(x - ox, y - oy) - mobile.OBSTACLE - mobile.FOOTPRINT
        )
        log(model, data, buf, i, phase, command, target, [x, y, 0.0])
        if i + 1 < n:
            advance(model, data, command, mobile.INTERPOLATE)
    buf["waypoint_error"] = np.linalg.norm(
        buf["achieved"][:, None, :] - goal[None, :, :], axis=2
    )
    return buf


def episode_return(buf):
    """Reward reaching the next target, early parking and safe passage."""
    phase = buf["phase"]
    distance = np.linalg.norm(buf["achieved"] - buf["target"], axis=1)
    progress = phase - np.minimum(1.0, distance)
    score = mobile.evaluate(buf)
    clearance_cost = max(0.0, 0.05 - float(buf["clearance"].min()))
    reward = (
        2.0 * float(progress.mean())
        + float(progress[-1])
        + 3.0 * score["success"]
        - 20.0 * clearance_cost
        - 2.0 * float(np.minimum(distance[-1], 0.04)) / 0.04
        - 0.04 * float(np.mean(np.square(np.diff(buf["action"], axis=0))))
    )
    return reward
