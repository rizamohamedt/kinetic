"""Closed-loop jaw targets on Kinetic's unchanged MuJoCo Panda and Firm arm."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from control_lab.grip import plan, slide_fraction
from studio_engine.engine import _contact_sensors, _evaluate
from studio_engine.planner import plan as stock
from studio_engine.scene import describe, normalize
from studio_engine.world import build

TESTS = {
    "new_layout": 810000,
    "mug_to_bowl": 820000,
    "raised_delivery": 830000,
    "reverse_low_friction": 840000,
}
TRAIN = 410000
VALID = 710000


def scenario(task, seed):
    """All split rules fixed before fitting. The policy receives no seed or task ID."""
    # Keep physics draws independent of the engine’s seeded layout stream.
    rng = np.random.default_rng([seed, 90210])
    shape = str(rng.choice(["block", "cylinder"]))
    goal = "tray"
    direction = "left_to_right"
    if task == "mug_to_bowl":
        shape, goal = "mug", "bowl"
    elif task == "raised_delivery":
        goal = "pedestal"
    elif task == "reverse_low_friction":
        direction, goal = "right_to_left", "bin"
    elif task not in ("train", "validation", "new_layout"):
        raise ValueError(task)
    mass = rng.uniform(0.08, 0.43)
    mu = np.exp(rng.uniform(np.log(0.13), np.log(1.2)))
    if task == "reverse_low_friction":
        mass = rng.uniform(0.24, 0.43)
        mu = rng.uniform(0.105, 0.18)
    # A noisy estimate of nominal static support demand. Observations use
    # the same value for RL and the load-aware analytic rule.
    estimate = mass * 9.81 / (2 * mu) * rng.uniform(0.8, 1.2)
    cfg = normalize(
        {
            "seed": seed,
            "object": shape,
            "goal": goal,
            "grip": "firm",
            "direction": direction,
            "variation": 1,
            "mass": mass,
            "friction": mu,
            "distractors": int(rng.integers(0, 4)),
        }
    )
    return cfg, float(estimate)


def preload(weights, estimate, slip, rate):
    """A linear state-feedback policy with per-finger saturation, in newtons."""
    a, b, c, d = weights
    u = 4.0 + 4.0 * (a + b * estimate / 8.0 + c * slip + d * rate)
    return min(20.4, max(0.8, u))


def setup(task, seed, mode):
    cfg, est = scenario(task, seed)
    if mode in ("standard", "precision"):
        cfg["grip"] = mode
    scene = describe(cfg)
    m, nsub = build(cfg, scene, False)
    scene["physics_hz"] = nsub * cfg["fps"]
    if mode == "standard":
        p = stock(m, scene)
    else:
        p = plan(m, scene, precision=(mode == "precision"))
    return cfg, scene, m, nsub, est, p


def rollout(env, mode, weights=None, record=False):
    """One episode. Future object states and the success flags are never inputs."""
    cfg, scene, m, nsub, est, (commands, tcp, phases) = env
    controls = commands.copy()
    frames = len(controls)
    ids = np.array([m.body(item["name"]).id for item in scene["objects"]])
    fingers = {
        m.body(side + "_finger").id: j for j, side in enumerate(("left", "right"))
    }
    d = mj.MjData(m)
    d.qpos[:9] = controls[0]
    d.ctrl[:] = controls[0]
    force = np.zeros((frames, 2), np.float32)
    pos = np.empty((frames, len(ids), 7), np.float32)
    a = {
        "objects": pos,
        "force": force,
        "goal_contact": np.zeros(frames, np.uint8),
        "qpos": np.empty((frames, 9), np.float32),
    }
    half = scene["objects"][0]["size"][1] / 2
    start = int(np.flatnonzero(phases == 2)[0])
    lift = int(np.flatnonzero(phases == 3)[0])
    end = int(np.flatnonzero(phases == 6)[0])
    tip = m.site("tcp").id
    adaptive = mode in ("rl", "analytic", "initial", "no_feedback")
    if mode == "initial":
        weights = (0.0, 0.0, 0.0, 0.0)
    if mode == "no_feedback":
        weights = (*weights[:2], 0.0, 0.0)
    slip = rate = 0.0
    for i in range(frames):
        if i:
            if adaptive and start <= i < end:
                # Use the preceding observation, before applying the next command.
                f = (
                    preload(weights, est, slip, rate)
                    if mode != "analytic"
                    else min(20.4, 1.0 + 1.3 * est)
                )
                opening = max(0.0, half - f / 850.0)
                if i < lift:
                    q = slide_fraction(min(1.0, (i - start + 1) / cfg["fps"]))
                    opening = 0.039 + q * (opening - 0.039)
                last = controls[i - 1, 7]
                controls[i, 7:] = min(last + 0.0025, max(last - 0.0025, opening))
            elif adaptive and i >= end:
                q = slide_fraction(min(1.0, (i - end + 1) / cfg["fps"]))
                controls[i, 7:] = controls[end - 1, 7] + q * (
                    0.039 - controls[end - 1, 7]
                )
            prev = controls[i - 1]
            delta = (controls[i] - prev) / nsub
            for j in range(1, nsub + 1):
                d.ctrl[:] = prev + delta * j
                mj.mj_step(m, d)
        mj.mj_forward(m, d)
        a["qpos"][i] = d.qpos[:9]
        pos[i, :, :3] = d.xpos[ids]
        pos[i, :, 3:] = d.xquat[ids][:, [1, 2, 3, 0]]
        a["goal_contact"][i] = _contact_sensors(
            m, d, ids[0], ids[1], fingers, force[i], None
        )
        if i == lift - 1:
            initial = d.site_xpos[tip, 2] - d.xpos[ids[0], 2]
            last_slip = 0.0
        elif lift <= i < end:
            offset = d.site_xpos[tip, 2] - d.xpos[ids[0], 2] - initial
            slip = min(2.0, max(0.0, offset / 0.002))
            rate = min(2.0, max(0.0, (offset - last_slip) / 0.001))
            last_slip = offset
    if not np.isfinite(d.qpos).all() or abs(d.time - (frames - 1) / cfg["fps"]) > 1e-5:
        raise RuntimeError("Integration error")
    if adaptive and (
        controls[:, 7:].min() < 0
        or controls[:, 7:].max() > 0.04
        or np.abs(np.diff(controls[:, 7:], axis=0)).max() * cfg["fps"] > 0.05000001
    ):
        raise ValueError("Invalid jaw control")
    result = _evaluate(
        cfg, scene, a, float(np.linalg.norm(d.joint("object_free").qvel[:3]))
    )
    mean = float(force[lift:end].mean())
    # Integrated terminal return. Reward sustained lift on incomplete attempts,
    # penalize wasted squeeze over transport and excessive sampled peaks.
    score = (
        float(result["success"])
        + 0.12 * float(result["checks"]["lifted_while_grasped"])
        - 0.34 * min(1.5, mean / 20.4)
        - 0.06 * min(1.5, result["peak_force"] / 22.0)
    )
    result.update(
        mean_pad_n=mean,
        reward=score,
        closing_mm=1000 * float(controls[lift - 1, 7]),
        min_open_mm=1000 * float(controls[lift:end, 7].min()),
    )
    if record:
        return result, (controls, tcp, phases), a
    return result
