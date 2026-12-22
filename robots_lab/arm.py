"""Drive the SO-101's fixed jaw into two spring-return switches in sequence."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .common import (
    CORAL,
    FPS,
    HERE,
    INK,
    PALE,
    SLATE,
    TEAL,
    WHITE,
    advance,
    base_scene,
    box,
    compile_scene,
    cylinder,
    log,
    normal_force,
    smooth,
    summarize,
    tag,
    trace,
)

TOP = 0.065
PHASES = [
    "approach orange",
    "press orange",
    "release orange",
    "cross to teal",
    "press teal",
    "release teal",
    "return home",
]
INTERPOLATE = True


def build(seed):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.248, 0.290, 2)
    y = rng.uniform(0.075, 0.119, 2) * np.array([-1, 1])
    points = np.array([[x[i], y[i], TOP] for i in range(2)])
    root = ET.parse(HERE / "so101" / "so101.xml").getroot()
    root, world, _ = base_scene(
        "arm", "SO-101", [0.70, -0.58, 0.48], [0.17, 0, 0.145], 34.0, 0.86, root
    )
    # The switches are separate one-axis spring bodies. Only their caps can
    # contact the jaws. Decorative bezels sit entirely below the travel stop.
    box(world, [0.16, 0, 0.0006], [0.31, 0.242, 0.0006], SLATE)
    for side in (-1, 1):
        box(world, [0.16, side * 0.231, 0.0013], [0.3, 0.001, 0.0002], PALE)
    for i, (x, y, z) in enumerate(points):
        cylinder(world, [x, y, 0.015], 0.048, 0.014, INK)
        cylinder(world, [x, y, 0.029], 0.044, 0.003, PALE)
        cylinder(world, [x, y, 0.033], 0.038, 0.002, SLATE)
        for sx in (-1, 1):
            cylinder(world, [x + sx * 0.04, y, 0.032], 0.0025, 0.0008, WHITE)
        cap = tag(world, "body", name=f"button{i}", pos=[x, y, z - 0.007])
        tag(
            cap,
            "joint",
            name=f"spring{i}",
            type="slide",
            axis="0 0 1",
            range="-.019 0",
            stiffness=180,
            springref=0.00131,
            damping=3.0,
            solreflimit=".005 1",
        )
        cylinder(cap, [0, 0, -0.015], 0.018, 0.013, SLATE)
        cylinder(
            cap,
            [0, 0, 0],
            0.030,
            0.007,
            [CORAL, TEAL][i],
            name=f"cap{i}",
            mass=0.024,
            physical=True,
            solref=".005 1",
            solimp=".97 .995 .001",
        )
        # White, single and double lines mark the order.
        for j in range(i + 1):
            box(
                cap, [0, 0.007 * (j - i * 0.5), 0.00705], [0.009, 0.0012, 0.0001], WHITE
            )
    m, xml = compile_scene(root)
    meta = {
        "robot": "SO-101",
        "task": "Press orange, then teal",
        "points": points.tolist(),
        "criterion": "Depress each switch by at least 10 mm in order with jaw contact above 0.5 N. Release both to within 2 mm of rest.",
        "phases": PHASES,
        "onboard": "wrist_cam",
        "command_units": "Joint angle targets in radians",
        "measured": "Fixed jaw tip center and planned Cartesian reference, m",
        "interpolate": INTERPOLATE,
    }
    return m, xml, meta


def plan(m, points):
    home = np.array([0.245, 0.0, 0.175])
    waypoints = []
    for x, y, z in points:
        waypoints.extend(
            [
                (0.75, 0.1, [x, y, 0.130]),
                (0.55, 0.25, [x, y, z - 0.015]),
                (0.50, 0.10, [x, y, 0.130]),
            ]
        )
    waypoints.append((0.70, 0.15, home))
    refs = [home]
    phases = [0]
    for j, (duration, dwell, dest) in enumerate(waypoints):
        prev = refs[-1]
        n = round(duration * FPS)
        for step in range(1, n + 1):
            refs.append(prev + (dest - prev) * smooth(step / n))
            phases.append(j)
        for _ in range(round(dwell * FPS)):
            refs.append(refs[-1])
            phases.append(j)
    # Damped least squares on a separate planning model. The simulation
    # receives position actuator commands, never the IK solution as state.
    scratch = mj.MjData(m)
    q = scratch.qpos
    q[:6] = [0.0, -0.7, 0.65, 1.10, 0.0, 0.12]
    jid = m.geom("fixed_jaw_box3").id
    jac = np.zeros((3, m.nv))
    extended = np.zeros((4, 4))
    extended[3, 1:4] = 0.1
    commands = []
    for ref in refs:
        for _ in range(40):
            mj.mj_forward(m, scratch)
            diff = ref - scratch.geom_xpos[jid]
            pitch = 1.05 - 4.0 * (ref[2] - 0.050)
            error = np.r_[diff, 0.1 * (pitch - q[1:4].sum())]
            if np.max(np.abs(error)) < 1.0e-7:
                break
            mj.mj_jacGeom(m, scratch, jac, None, jid)
            extended[:3] = jac[:, :4]
            dq = extended.T @ np.linalg.solve(
                extended @ extended.T + 1.0e-6 * np.eye(4), error
            )
            q[:4] = np.clip(
                q[:4] + dq / max(1.0, np.max(np.abs(dq)) / 0.18),
                m.jnt_range[:4, 0] + 0.005,
                m.jnt_range[:4, 1] - 0.005,
            )
        if np.linalg.norm(diff) > 0.0005:
            raise RuntimeError(
                f"IK outside reachable workspace at {ref}, residual {diff}, q={q}"
            )
        commands.append(q[:6].copy())
    return np.asarray(refs), np.asarray(commands), phases


def rollout(m, meta):
    refs, controls, phases = plan(m, meta["points"])
    data = mj.MjData(m)
    data.qpos[:6] = data.ctrl[:] = controls[0]
    mj.mj_forward(m, data)
    n = len(controls)
    buf = trace(m, n)
    buf["button_travel"] = np.zeros((n, 2))
    buf["button_force"] = np.zeros((n, 2))
    caps = {m.geom(f"cap{i}").id: i for i in range(2)}
    fingers = {m.body("gripper").id, m.body("moving_jaw_so101_v1").id}
    for i in range(n):
        cmd = controls[min(i + 1, n - 1)]
        log(m, data, buf, i, phases[i], cmd, refs[i], data.geom("fixed_jaw_box3").xpos)
        buf["button_travel"][i] = -data.qpos[-2:]
        for j in range(data.ncon):
            a, b = data.contact[j].geom
            if b in caps:
                a, b = b, a
            if a in caps and m.geom_bodyid[b] in fingers:
                buf["button_force"][i, caps[a]] += normal_force(m, data, j)
        if i + 1 < n:
            advance(m, data, cmd, INTERPOLATE)
    return buf


def evaluate(a):
    travel = a["button_travel"]
    force = a["button_force"]
    active = (travel >= 0.010) & (force > 0.5)
    first, second = [np.flatnonzero(c) for c in active.T]
    checks = {
        "orange_pressed": len(first) > 0,
        "teal_pressed": len(second) > 0,
        "order": bool(len(first) and len(second) and first[-1] < second[0]),
        "released": np.max(np.abs(travel[-5:])) < 0.002,
    }
    return summarize(
        checks,
        orange_travel_mm=travel[:, 0].max() * 1000,
        teal_travel_mm=travel[:, 1].max() * 1000,
        orange_peak_N=force[:, 0].max(),
        teal_peak_N=force[:, 1].max(),
        final_travel_mm=np.max(np.abs(travel[-1])) * 1000,
    )
