"""Replay actuator records and check measurements against the seeded dynamics."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from .capture import SCHEMA, TASKS, run
from .common import HEIGHT, HERE, WIDTH, advance


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _close(actual, expected, name, tol=1e-7):
    _require(
        np.shape(actual) == np.shape(expected)
        and np.allclose(actual, expected, atol=tol, rtol=1e-8),
        f"{name} disagrees with regenerated episode",
    )


def verify(path: str | Path) -> dict:
    """Verify a local episode. Return a report or raise ValueError on mismatch."""
    with h5py.File(path, "r") as h:
        _require(h.attrs.get("schema") == SCHEMA, "Unexpected episode schema")
        kind, seed = h.attrs["kind"], int(h.attrs["seed"])
        m, xml, meta, expected, summary = run(kind, seed)
        n = summary["frames"]
        _require(h["model/xml"].asstr()[()] == xml, "Scene XML changed")
        if kind == "arm":
            for name, ds in h["model/assets"].items():
                _require(
                    Path(name).name == name
                    and (HERE / "so101" / "assets" / name).read_bytes()
                    == ds[:].tobytes(),
                    "Mesh assets changed",
                )
            _require(len(h["model/assets"]) == m.nmesh, "Mesh inventory changed")
        saved = json.loads(h.attrs["summary"])
        for key in (
            "kind",
            "seed",
            "frames",
            "fps",
            "checks",
            "success",
            "task",
            "criterion",
            "robot",
            "nq",
            "nu",
            "nv",
        ):
            _require(saved[key] == summary[key], f"Summary mismatch for {key}")
        for key, num in summary["metrics"].items():
            _close(saved["metrics"][key], num, key, 1e-5)
        _require(
            bool(h.attrs["success"]) == summary["success"],
            "Episode success flag changed",
        )
        arrays = {key: h[key][:] for key in expected}
        for key, original in expected.items():
            _close(arrays[key], original, key)
        _require(
            TASKS[kind].evaluate(arrays)["checks"] == saved["checks"],
            "Task checks changed",
        )
        # Replay from only the initial state, controls and recorded external push.
        d = mj.MjData(m)
        d.qpos[:] = arrays["qpos"][0]
        d.qvel[:] = arrays["qvel"][0]
        d.ctrl[:] = arrays["ctrl"][0]
        mj.mj_forward(m, d)
        poses = h["camera_to_world"][:]
        calibration = h["intrinsics"][:]
        cameras = ["observer", meta["onboard"]]
        _require(
            poses.shape == (n, 2, 4, 4) and calibration.shape == (2, 3, 3),
            "Camera array shapes changed",
        )
        for j, camera in enumerate(cameras):
            f = HEIGHT / (2 * np.tan(float(m.camera(camera).fovy[0]) * np.pi / 360))
            _close(
                calibration[j],
                [
                    [f, 0.0, (WIDTH - 1) / 2],
                    [0.0, f, (HEIGHT - 1) / 2],
                    [0.0, 0.0, 1.0],
                ],
                "intrinsics",
            )
        max_q = 0.0
        max_v = 0.0
        for i in range(n):
            if i:
                kick = arrays["disturbance"][i - 1] if kind == "humanoid" else None
                advance(m, d, arrays["action"][i - 1], meta["interpolate"], kick)
            max_q = max(max_q, float(np.max(np.abs(d.qpos - arrays["qpos"][i]))))
            max_v = max(max_v, float(np.max(np.abs(d.qvel - arrays["qvel"][i]))))
            for j, camera in enumerate(cameras):
                c = d.camera(camera)
                x = np.eye(4)
                x[:3, :3] = c.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
                x[:3, 3] = c.xpos
                _close(poses[i, j], x, "camera_to_world")
        _require(max_q < 1.0e-7 and max_v < 1.0e-6, "Action replay diverged")
        # Driver rasterization can differ. Check shape, channel type and actual motion.
        for key in ("rgb", "robot_rgb"):
            ds = h[key]
            _require(
                ds.shape == (n, HEIGHT, WIDTH, 3) and ds.dtype == np.uint8,
                f"Invalid {key} array",
            )
            _require(
                not np.array_equal(ds[0], ds[n // 2]), f"No camera changes for {key}"
            )
        z = h["depth"]
        _require(
            z.shape == (n, HEIGHT, WIDTH) and z.dtype == np.float32,
            "Unexpected depth array",
        )
        for i in range(n):
            frame = z[i]
            _require(
                np.isfinite(frame).all() and frame.min() > 0.0,
                f"Invalid depth at frame {i}",
            )
    return {
        "verified": True,
        "kind": kind,
        "seed": seed,
        "frames": n,
        "success": summary["success"],
        "max_qpos_delta": max_q,
        "max_qvel_delta": max_v,
        "checks": summary["checks"],
    }
