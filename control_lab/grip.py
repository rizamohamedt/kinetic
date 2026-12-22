"""Deterministic Panda jaw preload and time scaling, for the Kinetic simulator."""
from __future__ import annotations

import numpy as np

PRELOAD_M = 0.024
MAX_SLIDE_SPEED = 0.050
# Seconds of motion, then seconds held at the endpoint. The first two phases
# use the original approach and descent verbatim.
TIMING = {
    2: (1.00, 0.20),  # grasp
    3: (1.50, 0.10),  # lift
    4: (1.70, 0.10),  # transfer
    5: (1.50, 0.15),  # lower
    6: (1.00, 0.15),  # release
    7: (0.96, 0.04),  # retreat
    8: (0.62, 0.18),  # home
}


def slide_fraction(t):
    """Trapezoidal slide velocity with equal 20% acceleration/deceleration windows."""
    ramp = 0.20
    if t < ramp:
        return t**2 / (2 * ramp * (1 - ramp))
    if t > 1 - ramp:
        return 1 - (1 - t)**2 / (2 * ramp * (1 - ramp))
    return (t - ramp / 2) / (1 - ramp)


def plan(m, scene, *, precision=False):
    """Reuse Kinetic waypoints and IK, changing preload and motion timing only."""
    from studio_engine.planner import DownwardIK, plan as stock_plan

    stock, reference, phases = stock_plan(m, scene)
    fps = scene['fps']
    first_grasp = np.flatnonzero(phases == 2)[0]
    controls = stock[:first_grasp].tolist()
    tcp = reference[:first_grasp].tolist()
    labels = phases[:first_grasp].tolist()
    initial_opening = float(stock[0, 7])
    half_width = float(scene['objects'][0]['size'][1]) * 0.5
    closed = max(0.0, half_width - PRELOAD_M)
    ik = DownwardIK(m)
    # Only the IK scratch model is initialized here. The live robot receives
    # position targets through the configured servos.
    q = stock[first_grasp - 1, :7].copy()
    ik.d.qpos[:7] = q
    for phase, (duration, dwell) in TIMING.items():
        if precision and phase in (3, 4, 5):
            duration = 2.60
        origin = np.asarray(tcp[-1])
        endpoint = reference[phases == phase][-1].copy()
        if phase in (5, 6):
            # Reduce the nominal drop to 0.2 mm from Kinetic's 3 mm.
            endpoint[2] -= 0.0028
        opening = controls[-1][-1]
        end_opening = closed if phase < 6 else initial_opening
        steps = max(1, round(duration * fps))
        for k in range(1, steps + 1):
            t = k / steps
            smooth = t**3 * (10 - 15 * t + 6 * t**2)
            xyz = origin + smooth * (endpoint - origin)
            if np.linalg.norm(xyz - tcp[-1]) > 1e-9:
                q = ik.solve(xyz)
            width = opening + slide_fraction(t) * (end_opening - opening)
            controls.append([*q, width, width])
            tcp.append(xyz)
            labels.append(phase)
        for _ in range(round(dwell * fps)):
            controls.append(controls[-1])
            tcp.append(tcp[-1])
            labels.append(phase)
    commands = np.asarray(controls)
    lower, upper = m.actuator_ctrlrange.T
    if not np.isfinite(commands).all() or np.any((commands < lower) | (commands > upper)):
        raise ValueError('Actuator position command outside model limits')
    if np.max(np.abs(np.diff(commands[:, 7:], axis=0))) * fps > MAX_SLIDE_SPEED + 1e-10:
        raise ValueError('Excessive jaw command rate')
    return commands, np.asarray(tcp), np.asarray(labels, dtype=np.uint8)


def replay_inputs(model, trajectory):
    controls, reference, phases = trajectory
    # Kinetic uses the same initial joint positions and zero initial velocity.
    # Object and distractor poses are the unmodified model defaults.
    position = model.qpos0.copy()
    position[:9] = controls[0]
    return dict(initial_qpos=position, initial_qvel=np.zeros(model.nv),
                controls=controls, reference=reference, phases=phases)
