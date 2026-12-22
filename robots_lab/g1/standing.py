"""Offline G1 standing perturbations using an external Menagerie checkout."""

import csv
import math
import sys
from pathlib import Path

import mujoco as mj
import numpy as np


def model(folder):
    xml = (
        (folder / "g1.xml")
        .read_text()
        .replace("<worldbody>", '<worldbody><geom type="plane" size="0 0 0.1"/>')
    )
    assets = {p.name: p.read_bytes() for p in (folder / "assets").glob("*.STL")}
    m = mj.MjModel.from_xml_string(xml, assets)
    assert (m.nu, m.nq) == (29, 36)
    return m


def trial(m, angle, force, feedback=False):
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("stand").id)
    direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
    ankles = [
        m.actuator(f"{side}_ankle_{axis}_joint").id
        for side in ("left", "right")
        for axis in ("pitch", "roll")
    ]
    low = 1.0
    tilt = 0.0
    for _ in range(round(4 / m.opt.timestep)):
        d.body("pelvis").xfrc_applied[:2] = direction * (
            force if 1 <= d.time < 1.1 else 0
        )
        if feedback and d.time > 0.9:
            pitch, roll = np.clip(0.1 * d.qvel[:2], -0.22, 0.22)
            d.ctrl[ankles] = [pitch, -roll, pitch, -roll]
        mj.mj_step(m, d)
        low = min(low, d.qpos[2])
        tilt = max(
            tilt, math.degrees(math.acos(np.clip(d.body("pelvis").xmat[8], -1, 1)))
        )
    assert abs(d.time - 4) < 1e-6 and np.isfinite(d.qpos).all()
    return [
        angle,
        force,
        low,
        tilt,
        np.linalg.norm(d.qvel[:3]),
        int(low >= 0.6 and tilt < 35 and np.linalg.norm(d.qvel[:3]) < 0.1),
    ]


if __name__ == "__main__":
    m = model(Path(sys.argv[1]))
    with Path(__file__).with_name("standing.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "test",
                "controller",
                "angle_deg",
                "force_N",
                "min_height_m",
                "max_tilt_deg",
                "final_speed_m_s",
                "pass",
            ]
        )
        for test, angles, forces in [
            ("control", [0], [0]),
            ("original", range(0, 360, 45), [10, 30, 60, 100]),
            ("offset", np.arange(22.5, 360, 45), [50, 75, 90, 110]),
        ]:
            for feedback in (False, True):
                mode = "feedback" if feedback else "stand"
                rows = [
                    trial(m, a, force, feedback) for force in forces for a in angles
                ]
                print(test, mode, len(rows), sum(row[-1] for row in rows), flush=True)
                writer.writerows([[test, mode, *row] for row in rows])
