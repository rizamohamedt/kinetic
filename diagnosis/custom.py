"""Open-loop replay for a trusted local MuJoCo position-controlled model."""

import numpy as np

from .core import diagnose


def analyze(xml, t, commands, observed, scale):
    import mujoco as mj

    m = mj.MjModel.from_xml_path(str(xml))
    t = np.asarray(t, float)
    u = np.asarray(commands, float)
    if u.ndim == 1:
        u = u[:, None]
    if u.shape != (len(t), m.nu) or not np.isfinite(u).all() or len(t) < 2:
        raise ValueError("Supply one control vector per timestamp")
    steps = np.diff(t) / m.opt.timestep
    if not np.allclose(steps, np.rint(steps), atol=1e-6, rtol=0) or np.any(steps < 1):
        raise ValueError("Intervals must be positive multiples of the model timestep")

    def run(delay):
        d = mj.MjData(m)
        samples = [d.qpos.copy()]
        for j, n in enumerate(steps):
            d.ctrl[:] = u[max(0, j - delay)]
            mj.mj_step(m, d, nstep=round(n))
            samples.append(d.qpos.copy())
        return np.stack(samples)

    ref = run(0)
    grid = {f"delay {n} samples": run(n) for n in range(1, min(len(t), 17))}
    return ref, grid, diagnose(t, ref, observed, scale, grid)
