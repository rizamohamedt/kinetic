"""Free-standing biped that reaches two optical targets under a horizontal impulse."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .common import (
    CORAL,
    FPS,
    GOLD,
    INK,
    PALE,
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
    normal_force,
    rod,
    smooth,
    summarize,
    tag,
    trace,
)

BASE_Z = 0.675
SHOULDER = np.array([0.0, -0.230, 0.335])
UPPER = 0.245
FOREARM = 0.225
INTERPOLATE = True
PHASES = [
    "stand",
    "reach low",
    "hold low",
    "reach high",
    "resist push",
    "recover",
    "hold high",
]


def _joint(body, act, name, axis, limits, kp, kv, tau):
    tag(
        body,
        "joint",
        name=name,
        type="hinge",
        axis=axis,
        range=limits,
        damping=0.32,
        armature=0.014,
    )
    tag(
        act,
        "position",
        name=name,
        joint=name,
        ctrlrange=limits,
        kp=kp,
        kv=kv,
        forcerange=[-tau, tau],
    )


def _leg(torso, act, side, sign):
    leg = tag(torso, "body", name=side + "_thigh", pos=[0, 0.103 * sign, 0.0])
    _joint(leg, act, side + "_hip_roll", [1, 0, 0], [-0.5, 0.5], 1100, 68, 90)
    _joint(leg, act, side + "_hip_pitch", [0, 1, 0], [-1.2, 0.7], 1300, 70, 100)
    cylinder(leg, [0, 0, 0], 0.057, 0.056, SLATE, zaxis="0 1 0", mass=0.38)
    rod(leg, [0, 0, -0.045], [0, 0, -0.249], 0.06, WHITE, mass=1.75, physical=True)
    box(leg, [0.054, 0, -0.145], [0.007, 0.025, 0.056], PALE)
    shin = tag(leg, "body", name=side + "_shin", pos=[0, 0, -0.30])
    _joint(shin, act, side + "_knee", [0, 1, 0], [-0.08, 1.6], 1300, 70, 95)
    cylinder(shin, [0, 0, 0], 0.053, 0.059, INK, zaxis="0 1 0", mass=0.38)
    cylinder(shin, [0, 0.06 * sign, 0], 0.034, 0.005, TEAL, zaxis="0 1 0")
    rod(shin, [0, 0, -0.046], [0, 0, -0.248], 0.048, WHITE, mass=1.15, physical=True)
    box(shin, [0.044, 0, -0.095], [0.007, 0.024, 0.044], SLATE)
    foot = tag(shin, "body", name=side + "_foot", pos=[0, 0, -0.30])
    _joint(foot, act, side + "_ankle_pitch", [0, 1, 0], [-0.6, 0.6], 1250, 65, 75)
    _joint(foot, act, side + "_ankle_roll", [1, 0, 0], [-0.45, 0.45], 1150, 65, 70)
    cylinder(foot, [0, 0, 0], 0.039, 0.049, SLATE, zaxis="0 1 0", mass=0.22)
    box(
        foot,
        [0.036, 0, -0.044],
        [0.119, 0.066, 0.031],
        INK,
        name=side + "_sole",
        mass=0.75,
        physical=True,
        friction="1.45 .005 .0005",
        solref=".006 1",
        solimp=".96 .995 .001",
    )
    box(foot, [0.072, 0, -0.016], [0.078, 0.061, 0.018], WHITE)
    box(foot, [0.151, 0, -0.037], [0.006, 0.063, 0.012], TEAL)


def _arm(torso, act, side, sign):
    arm = tag(torso, "body", name=side + "_arm", pos=[0, 0.230 * sign, 0.335])
    _joint(arm, act, side + "_swivel", [0, 0, 1], [-1.0, 1.0], 160, 6, 24)
    _joint(arm, act, side + "_lift", [0, -1, 0], [-1.3, 2.3], 260, 10, 34)
    ball(arm, [0, 0, 0], 0.065, SLATE, mass=0.28)
    cylinder(arm, [0, 0.058 * sign, 0], 0.043, 0.009, TEAL, zaxis="0 1 0")
    rod(arm, [0, 0, -0.05], [0, 0, -0.208], 0.044, WHITE, mass=0.70, physical=True)
    fore = tag(arm, "body", name=side + "_forearm", pos=[0, 0, -UPPER])
    _joint(fore, act, side + "_elbow", [0, -1, 0], [0.0, 2.5], 180, 6.5, 24)
    cylinder(fore, [0, 0, 0], 0.045, 0.048, INK, zaxis="0 1 0", mass=0.22)
    rod(fore, [0, 0, -0.044], [0, 0, -0.153], 0.039, WHITE, mass=0.42, physical=True)
    cylinder(fore, [0, 0, -0.18], 0.039, 0.016, TEAL)
    ball(
        fore,
        [0, 0, -FOREARM],
        0.043,
        SLATE,
        mass=0.20,
        physical=True,
        name=side + "_palm",
    )


def build(seed):
    rng = np.random.default_rng(seed)
    goals = np.array(
        [
            [
                rng.uniform(0.27, 0.33),
                rng.uniform(-0.365, -0.29),
                rng.uniform(0.79, 0.88),
            ],
            [
                rng.uniform(0.315, 0.385),
                rng.uniform(-0.30, -0.21),
                rng.uniform(1.105, 1.185),
            ],
        ]
    )
    push = [
        float(rng.uniform(14.0, 23.0)),
        float(rng.choice([-1, 1]) * rng.uniform(9.0, 18.0)),
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    root, world, act = base_scene(
        "humanoid",
        "Reach and balance",
        [0.61, -2.67, 1.18],
        [0.11, -0.045, 0.655],
        34.0,
        2.1,
    )
    # Colored hoops are non-contact optical targets. Their centers are the goals.
    for center, paint in zip(goals, [CORAL, TEAL]):
        for j in range(28):
            t0, t1 = np.array([j, j + 1]) * np.pi / 14

            def point(t, center=center):
                return center + 0.063 * np.array(
                    [0.976 * np.cos(t), 0.218 * np.cos(t), np.sin(t)]
                )

            rod(world, point(t0), point(t1), 0.0065, paint)
        ball(world, center, 0.011, paint)
    for s in (-1, 1):
        box(world, [0.035, s * 0.176, 0.0003], [0.132, 0.003, 0.0002], TEAL)
        for x in (-0.095, 0.165):
            box(world, [x, s * 0.105, 0.0003], [0.003, 0.072, 0.0002], TEAL)
    torso = tag(world, "body", name="torso", pos=[0, 0, BASE_Z])
    tag(torso, "freejoint", name="floating_base")
    box(torso, [0, 0, 0.028], [0.074, 0.117, 0.058], SLATE, mass=3.4, physical=True)
    cylinder(torso, [0, 0, 0.125], 0.075, 0.059, INK, mass=1.3)
    cylinder(torso, [0, 0, 0.13], 0.077, 0.015, TEAL)
    box(torso, [0, 0, 0.265], [0.079, 0.133, 0.105], WHITE, mass=5.5, physical=True)
    cylinder(torso, [0, 0, 0.335], 0.041, 0.214, INK, zaxis="0 1 0")
    box(torso, [0.079, 0, 0.281], [0.006, 0.080, 0.049], SLATE)
    for i in range(3):
        box(
            torso,
            [0.086, -0.04 + 0.04 * i, 0.282],
            [0.002, 0.012, 0.016],
            TEAL if i < 2 else GOLD,
        )
    cylinder(torso, [0, 0, 0.387], 0.049, 0.036, INK, mass=0.23)
    box(torso, [0, 0, 0.475], [0.07, 0.094, 0.073], WHITE, mass=1.12, physical=True)
    box(torso, [0.067, 0, 0.486], [0.017, 0.096, 0.041], INK)
    for side, sign in [("left", 1), ("right", -1)]:
        cylinder(torso, [0.085, sign * 0.045, 0.486], 0.016, 0.004, TEAL, zaxis="1 0 0")
        _leg(torso, act, side, sign)
        _arm(torso, act, side, sign)
    camera(torso, "head", [0.094, -0.025, 0.50], [0.40, -0.305, 0.344], 90.0)
    m, xml = compile_scene(root)
    return (
        m,
        xml,
        {
            "robot": "Balancing biped",
            "task": "Reach two rings and absorb a push",
            "points": goals.tolist(),
            "criterion": "Hold both targets within 3 cm, stay within 6 degrees of upright, keep both feet loaded and slip less than 2 cm.",
            "phases": PHASES,
            "push": push,
            "onboard": "head",
            "command_units": "Joint angle targets in radians",
            "measured": "Right palm center and active optical target, m",
            "interpolate": INTERPOLATE,
        },
    )


def reach(d, pt):
    # Geometric two-link IK in the measured local shoulder plane. No base commands.
    R = d.body("torso").xmat.reshape(3, 3)
    x, y, z = R.T @ (pt - d.body("torso").xpos) - SHOULDER
    yaw = np.arctan2(y, x)
    c = (x * x + y * y + z * z - UPPER**2 - FOREARM**2) / (2 * UPPER * FOREARM)
    elbow = np.arccos(np.clip(c, -1.0, 1.0))
    lift = np.arctan2(np.hypot(x, y), -z) - np.arctan2(
        FOREARM * np.sin(elbow), UPPER + FOREARM * c
    )
    return np.array([yaw, lift, elbow])


def rollout(m, meta):
    data = mj.MjData(m)
    idx = {m.actuator(i).name: i for i in range(m.nu)}

    def arm_idx(side):
        return [idx[side + "_" + joint] for joint in ("swivel", "lift", "elbow")]

    right, left = arm_idx("right"), arm_idx("left")
    rest = np.array([-0.18, -0.05, 0.40])
    rest_l = np.array([-0.18, -0.12, 0.35])
    data.ctrl[right] = rest
    data.ctrl[left] = rest_l
    data.qpos[7:] = data.ctrl
    mj.mj_forward(m, data)
    n = 4 * FPS + 1
    buf = trace(m, n)
    buf["foot_pos"] = np.zeros((n, 2, 3))
    buf["foot_force"] = np.zeros((n, 2))
    buf["com"] = np.zeros((n, 3))
    buf["tilt_deg"] = np.zeros(n)
    soles = [m.geom(s + "_sole").id for s in ("left", "right")]
    low, high = np.array(meta["points"])
    for i in range(n):
        t = i / FPS
        a = smooth((t - 0.25) / 1.1)
        b = smooth((t - 1.95) / 1.1)
        action = np.zeros(m.nu)
        action[right] = (1 - a) * rest + a * (
            (1 - b) * reach(data, low) + b * reach(data, high)
        )
        action[left] = rest_l + np.array([0.02, -0.63, 0.12]) * a
        R = data.body("torso").xmat.reshape(3, 3)
        # Adjust ankle targets from signed torso tilt about each local axis.
        for side in ("left", "right"):
            action[idx[side + "_ankle_pitch"]] = 0.22 * R[0, 2]
            action[idx[side + "_ankle_roll"]] = -0.22 * R[1, 2]
        phase = int(
            np.searchsorted([0.25, 1.35, 1.95, 2.35, 2.50, 3.25], t, side="right")
        )
        target = low if t < 1.95 else high
        if phase == 4:
            buf["disturbance"][i] = meta["push"]
        buf["foot_pos"][i] = data.geom_xpos[soles]
        buf["com"][i] = data.subtree_com[m.body("torso").id]
        buf["tilt_deg"][i] = np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))
        for j in range(data.ncon):
            for k, sole in enumerate(soles):
                if (
                    sole in data.contact[j].geom
                    and m.geom("floor").id in data.contact[j].geom
                ):
                    buf["foot_force"][i, k] += normal_force(m, data, j)
        action = np.clip(action, m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        log(m, data, buf, i, phase, action, target, data.geom("right_palm").xpos)
        if i + 1 < n:
            advance(m, data, action, INTERPOLATE, buf["disturbance"][i])
    return buf


def evaluate(a):
    err = np.linalg.norm(a["achieved"] - a["target"], axis=1)
    low = float(err[a["phase"] == 2][-8:].max())
    high = float(err[a["phase"] == 6][-8:].max())
    drift = np.linalg.norm(
        a["foot_pos"][:, :, :2] - a["foot_pos"][0, :, :2], axis=-1
    ).max()
    tilt = a["tilt_deg"].max()
    load = a["foot_force"][5:].min()
    checks = {
        "low": low < 0.03,
        "high": high < 0.03,
        "standing": tilt < 6.0,
        "loaded": load > 1.0,
        "stable_feet": drift < 0.02,
        "perturbed": np.linalg.norm(a["disturbance"][:, :3], axis=1).max() > 0,
    }
    return summarize(
        checks,
        low_hold_error_cm=100 * low,
        high_hold_error_cm=100 * high,
        max_tilt_deg=tilt,
        foot_slip_mm=drift * 1000,
        min_foot_load_N=load,
        impulse_Ns=np.linalg.norm(a["disturbance"][:, :3], axis=1).sum() / FPS,
    )
