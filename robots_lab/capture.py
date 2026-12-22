"""Generate a reproducible robot episode with synchronized external and onboard views."""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import mujoco as mj
import numpy as np

from . import arm, humanoid, mobile
from .common import FPS, HEIGHT, HERE, SUBSTEPS, WIDTH

TASKS = {"arm": arm, "mobile": mobile, "humanoid": humanoid}
ALIASES = {
    "so101": "arm",
    "so-101": "arm",
    "so_101": "arm",
    "rover": "mobile",
    "biped": "humanoid",
}
SCHEMA = "robot-lab-1.0"


def _json(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _checked(kind, seed):
    name = str(kind).strip().lower()
    name = ALIASES.get(name, name)
    if name not in TASKS:
        raise ValueError("Choose arm, mobile or humanoid")
    if (
        isinstance(seed, bool)
        or not isinstance(seed, (int, np.integer))
        or not 0 <= seed <= 2**53 - 1
    ):
        raise ValueError("Seed must be a nonnegative integer below 2⁵³")
    return name, int(seed)


def _scene_data(m, meta):
    meta = dict(meta)
    meta["joints"] = [
        {
            "name": m.joint(j).name,
            "qpos": int(m.jnt_qposadr[j]),
            "qvel": int(m.jnt_dofadr[j]),
            "type": mj.mjtJoint(int(m.jnt_type[j])).name,
        }
        for j in range(m.njnt)
    ]
    meta["actuators"] = [m.actuator(j).name for j in range(m.nu)]
    meta["range"] = m.actuator_ctrlrange.tolist()
    meta["camera"] = {
        "width": WIDTH,
        "height": HEIGHT,
        "name": "observer",
        "convention": "OpenCV x right, y down, z forward. Pixel centers start at (0,0).",
    }
    return meta


def run(kind, seed):
    name, seed = _checked(kind, seed)
    task = TASKS[name]
    m, xml, meta = task.build(seed)
    data = task.rollout(m, meta)
    # A final sample has no successor. Retain the last applied actuator target.
    data["action"][-1] = data["ctrl"][-1]
    data["error"] = np.linalg.norm(data["achieved"] - data["target"], axis=1)
    for key, a in data.items():
        if not np.isfinite(a).all():
            raise RuntimeError(f"Nonfinite {key}")
    n = len(data["time"])
    summary = dict(
        kind=name,
        robot=meta["robot"],
        task=meta["task"],
        seed=seed,
        frames=n,
        fps=FPS,
        duration=(n - 1) / FPS,
        physics_hz=FPS * SUBSTEPS,
        engine="MuJoCo " + mj.__version__,
        nq=m.nq,
        nv=m.nv,
        nu=m.nu,
        width=WIDTH,
        height=HEIGHT,
        criterion=meta["criterion"],
        **task.evaluate(data),
    )
    summary["reason"] = (
        "ok"
        if summary["success"]
        else ", ".join(k for k, v in summary["checks"].items() if not v)
    )
    return m, xml, _scene_data(m, meta), data, summary


def _sensors(h, m, meta, qpos):
    frames = len(qpos)
    shape = (frames, HEIGHT, WIDTH)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    opt.sitegroup[:] = 0
    d = mj.MjData(m)
    camera_names = ["observer", meta["onboard"]]
    intrinsics = []
    for name in camera_names:
        f = HEIGHT / (2 * np.tan(float(m.camera(name).fovy[0]) * np.pi / 360))
        intrinsics.append(
            [[f, 0.0, (WIDTH - 1) / 2], [0.0, f, (HEIGHT - 1) / 2], [0.0, 0.0, 1.0]]
        )
    poses = np.tile(np.eye(4), (frames, 2, 1, 1))
    recordings = []
    for n, name in enumerate(camera_names):
        ds = h.create_dataset(
            ["rgb", "robot_rgb"][n],
            shape=(*shape, 3),
            dtype="u1",
            chunks=(1, HEIGHT, WIDTH, 3),
            compression="gzip",
            compression_opts=1,
        )
        ds.attrs["camera"] = name
        ds.attrs["channels"] = "RGB"
        recordings.append(ds)
    depth = h.create_dataset(
        "depth",
        shape=shape,
        dtype="<f4",
        chunks=(1, HEIGHT, WIDTH),
        shuffle=True,
        compression="gzip",
        compression_opts=1,
    )
    depth.attrs["units"] = "m along optical axis"
    depth.attrs["camera"] = camera_names[0]
    near, far = {"arm": (0.65, 1.30), "mobile": (3.1, 4.1), "humanoid": (2.15, 3.8)}[
        h.attrs["kind"]
    ]
    depth.attrs["preview_near"] = near
    depth.attrs["preview_far"] = far
    with mj.Renderer(m, height=HEIGHT, width=WIDTH) as renderer:
        for i, q in enumerate(qpos):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            for j, name in enumerate(camera_names):
                c = d.camera(name)
                poses[i, j, :3, :3] = c.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
                poses[i, j, :3, 3] = c.xpos
                renderer.update_scene(d, camera=name, scene_option=opt)
                recordings[j][i] = renderer.render()
                if j == 0:
                    renderer.enable_depth_rendering()
                    depth[i] = renderer.render()
                    renderer.disable_depth_rendering()
    h.create_dataset("camera_to_world", data=poses).attrs["camera_order"] = _json(
        camera_names
    )
    h.create_dataset("intrinsics", data=intrinsics).attrs["camera_order"] = _json(
        camera_names
    )


def _model(h, xml, kind):
    g = h.create_group("model")
    g.create_dataset("xml", data=xml, dtype=h5py.string_dtype("utf-8"))
    if kind == "arm":
        g.attrs["source"] = (
            "https://github.com/google-deepmind/mujoco_menagerie/tree/3abca2e302625cec9429c49806121ea2855cef81/robotstudio_so101"
        )
        g.attrs["changes"] = (
            "Scene adds two spring-loaded switches, a floor, lighting and a fixed external camera. Solver settings are adjusted. STL meshes are unchanged."
        )
        g.create_dataset(
            "license",
            data=(HERE / "so101" / "LICENSE").read_text(),
            dtype=h5py.string_dtype("utf-8"),
        )
        assets = g.create_group("assets")
        for part in ET.fromstring(xml).findall("./asset/mesh"):
            name = part.get("file")
            raw = np.fromfile(HERE / "so101" / "assets" / name, dtype=np.uint8)
            assets.create_dataset(
                name, data=raw, compression="gzip", compression_opts=4
            )


def generate(kind: str, seed: int, path: str | Path) -> dict:
    """Record a complete HDF5 episode atomically and return JSON-safe metrics."""
    m, xml, meta, data, summary = run(kind, seed)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".h5", delete=False) as fp:
        tmp = Path(fp.name)
    try:
        with h5py.File(tmp, "w") as h:
            h.attrs["schema"] = SCHEMA
            h.attrs["scene"] = _json(meta)
            h.attrs["summary"] = _json(summary)
            h.attrs["config"] = _json(
                {
                    "kind": summary["kind"],
                    "seed": summary["seed"],
                    "prompt": summary["task"],
                }
            )
            h.attrs["kind"] = summary["kind"]
            h.attrs["seed"] = summary["seed"]
            h.attrs["success"] = summary["success"]
            h.attrs["fps"] = FPS
            for k, values in data.items():
                h.create_dataset(k, data=values)
            h["phase"].attrs["names"] = _json(meta["phases"])
            h["action"].attrs["names"] = _json(meta["actuators"])
            h["action"].attrs["units"] = meta["command_units"]
            h["action"].attrs["semantics"] = "Endpoint control for next interval. " + (
                "Linearly ramp from ctrl over 25 physics steps."
                if meta["interpolate"]
                else "Hold constant for 25 physics steps."
            )
            h["ctrl"].attrs["units"] = meta["command_units"]
            h["time"].attrs["units"] = "s"
            h["disturbance"].attrs["units"] = (
                "Torso external wrench over next interval in world frame, N and N m"
            )
            h["error"].attrs["units"] = "m"
            h["actuator_force"].attrs["units"] = "N m"
            for key in ("achieved", "target"):
                h[key].attrs["description"] = meta["measured"]
            for key, unit in [
                ("foot_force", "N"),
                ("button_force", "N"),
                ("button_travel", "m"),
                ("tilt_deg", "degrees"),
                ("speed", "m/s"),
                ("heading", "rad"),
                ("waypoint_error", "m"),
                ("clearance", "m"),
                ("foot_pos", "m"),
                ("com", "m"),
            ]:
                if key in h:
                    h[key].attrs["units"] = unit
            _model(h, xml, summary["kind"])
            _sensors(h, m, meta, data["qpos"])
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return summary
