"""Scripted point-to-point demonstration. No object state is set during playback."""

from __future__ import annotations

import mujoco as mj
import numpy as np

from .world import TCP_OFFSET


class DownwardIK:
    """Damped least squares for a fixed top-down end-effector orientation."""

    def __init__(self, model):
        self.m = model
        self.d = mj.MjData(model)
        self.hand = model.body("hand").id
        self.d.qpos[:7] = [0, -0.3, 0, -2.4, 0, 2.1, np.pi / 4]
        self.desired = np.diag([1.0, -1.0, -1.0])
        self.jac = np.zeros((6, model.nv))
        self.reg = np.eye(6) * 1e-5
        self.limits = model.jnt_range[:7].copy()

    def solve(self, target):
        d, m = self.d, self.m
        q = d.qpos[:7]
        for _ in range(35):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            R = d.xmat[self.hand].reshape(3, 3)
            tcp = d.xpos[self.hand] + TCP_OFFSET * R[:, 2]
            delta = self.desired @ R.T
            w = (delta - delta.T) * 0.5
            error = np.array([*(target - tcp), w[2, 1], w[0, 2], w[1, 0]])
            if np.max(np.abs(error)) < 2e-7:
                return q.copy()
            mj.mj_jac(m, d, self.jac[:3], self.jac[3:], tcp, self.hand)
            J = self.jac[:, :7]
            dq = J.T @ np.linalg.solve(J @ J.T + self.reg, error)
            q[:] = np.clip(
                q + dq / max(1.0, np.max(abs(dq)) / 0.18),
                self.limits[:, 0] + 0.005,
                self.limits[:, 1] - 0.005,
            )
        raise RuntimeError(f"IK could not reach {target}, residual {np.linalg.norm(error):.4g}.")


def plan(m, scene):
    """Episode phases, joint controls and TCP reference at every capture time."""
    start, goal = scene["objects"][:2]
    p = np.asarray(start["pose"][:3])
    xy = goal["pose"][:2]
    grip_z = p[2] + 0.005
    pick = [*p[:2], grip_z]
    support_height = goal.get("support_height", goal["wall"])
    place = [*xy, grip_z + support_height + 0.003]
    # Each pad requests 9 mm of compliant closure past nominal contact.
    closed = start["size"][1] * 0.5 - 0.009
    opening = 0.039
    home = [0.427, 0, 0.248]
    hover = 0.184
    waypoints = [
        # motion seconds, dwell seconds, desired tcp, finger opening per side
        (0.85, 0.05, [*p[:2], hover], opening),
        (0.95, 0.14, pick, opening),
        (0.34, 0.18, pick, closed),
        (0.92, 0.08, [*p[:2], hover], closed),
        (1.36, 0.09, [*xy, hover], closed),
        (0.94, 0.16, place, closed),
        (0.34, 0.16, place, opening),
        (0.96, 0.04, [*xy, 0.228], opening),
        (0.62, 0.18, home, opening),
    ]
    fps = scene["fps"]
    ik = DownwardIK(m)
    last = np.array([*home, opening])
    q = ik.solve(last[:3])
    controls = [[*q, opening, opening]]
    reference = [last[:3].copy()]
    phases = [0]
    for phase, (duration, dwell, location, opening) in enumerate(waypoints):
        target = np.array([*location, opening])
        n = max(1, round(duration * fps))
        for step in range(1, n + 1):
            s = step / n
            smooth = s**3 * (10 - 15 * s + 6 * s * s)
            pose = last + (target - last) * smooth
            if np.linalg.norm(pose[:3] - reference[-1]) > 1e-9:
                q = ik.solve(pose[:3])
            controls.append([*q, pose[3], pose[3]])
            reference.append(pose[:3].copy())
            phases.append(phase)
        for _ in range(round(dwell * fps)):
            controls.append(controls[-1])
            reference.append(reference[-1])
            phases.append(phase)
        last = target
    return np.asarray(controls), np.array(reference), np.asarray(phases, dtype=np.uint8)
