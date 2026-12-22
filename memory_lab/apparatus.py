"""Generate paired MuJoCo tabletop revisits with calibrated camera transforms."""

from __future__ import annotations

from dataclasses import replace

import mujoco as mj
import numpy as np
from studio_engine.engine import _rollout
from studio_engine.scene import describe, normalize
from studio_engine.world import build

from .reprojection import Camera, View

ANGLES = (25, 45)
METHODS = ("latest", "recent4", "one_prior", "memory")
FIRST_SEED = 1200
N_SCENES = 24


def config(index):
    return normalize(
        {
            "seed": FIRST_SEED + index,
            "object": ("mug", "block", "cylinder")[index % 3],
            "goal": ("bowl", "tray", "bin")[(index // 3) % 3],
            "color": ("red", "teal", "orange", "purple", "blue", "yellow")[index % 6],
            "goal_color": ("white", "gray")[(index // 2) % 2],
            "direction": ("left_to_right", "right_to_left")[index % 2],
            "variation": 0.85,
            "distractors": 1 + (index // 2) % 4,
            "width": 320,
            "height": 240,
            "fps": 20,
        }
    )


def simulate_scene(index):
    cfg = config(index)
    scene = describe(cfg)
    model, nsub = build(cfg, scene, True)
    scene["physics_hz"] = nsub * cfg["fps"]
    arrays, summary = _rollout(model, nsub, cfg, scene, True)
    initial, after = arrays["sim_qpos"][[0, -1]]
    moved_m = float(
        np.linalg.norm(arrays["objects"][-1, 0, :3] - arrays["objects"][0, 0, :3])
    )
    return cfg, scene, model, initial, after, summary["success"], moved_m


def _look(eye, aim):
    z = aim - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    mat = np.eye(4)
    mat[:3, :3] = np.column_stack((x, y, z))
    mat[:3, 3] = eye
    return mat


def camera_path(cfg, scene):
    """All poses come from calibration and a fixed path, independent of rendered pixels."""
    spec = scene["camera"]
    T = np.array(spec["camera_to_world"], dtype=float)
    target = Camera(spec["width"], spec["height"], np.array(spec["intrinsics"]), T)
    R, center = T[:3, :3], T[:3, 3]
    aim = np.array(spec["target"])
    bank = []
    # Three nearby views, never the query pose. Offsets are in camera coordinates, m.
    for delta in (
        (-0.125, -0.035, 0.025),
        (0.110, -0.025, 0.020),
        (0.015, 0.085, -0.045),
    ):
        eye = center + R @ delta
        bank.append(replace(target, camera_to_world=_look(eye, aim)))
    sign = 1 if cfg["direction"] == "left_to_right" else -1
    recent = {}
    for angle in ANGLES:
        group = []
        for step in (3, 2, 1, 0):
            theta = np.deg2rad(sign * (angle + 1.5 * step))
            c, s = np.cos(theta), np.sin(theta)
            yaw = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            away = np.eye(4)
            away[:3, :3] = R @ yaw
            away[:3, 3] = center + R @ [
                sign * (0.04 + 0.008 * step),
                -0.018 + 0.004 * step,
                0.025,
            ]
            group.append(replace(target, camera_to_world=away))
        recent[angle] = group
    assert all(
        np.linalg.norm(cam.camera_to_world[:3, 3] - center) > 0.04
        for cam in bank + [x for group in recent.values() for x in group]
    )
    return target, bank, recent


class Sensor:
    """Render RGB, positive optical-axis depth and target-object masks with MuJoCo."""

    def __init__(self, model, camera):
        self.model = model
        self.data = mj.MjData(model)
        self.options = mj.MjvOption()
        self.options.geomgroup[3] = 0
        self.options.sitegroup[:] = 0
        self.renderer = mj.Renderer(model, height=camera.height, width=camera.width)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.renderer.close()

    def render(self, qpos, camera, mask=False):
        m, d = self.model, self.data
        renderer = self.renderer
        d.qpos[:] = qpos
        T = camera.camera_to_world
        pos = T[:3, 3]
        orientation = T[:3, :3] * np.array([1.0, -1.0, -1.0])
        m.camera("observer").pos[:] = pos
        mj.mju_mat2Quat(m.camera("observer").quat, orientation.ravel())
        mj.mj_forward(m, d)
        renderer.update_scene(d, camera="observer", scene_option=self.options)
        # Check actual model extrinsics after updating the fixed world camera.
        np.testing.assert_allclose(d.camera("observer").xpos, pos, atol=1e-8)
        np.testing.assert_allclose(
            d.camera("observer").xmat.reshape(3, 3), orientation, atol=1e-8
        )
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        far = m.vis.map.zfar * m.stat.extent
        depth[depth >= far - 1e-3] = 0
        observation = View(camera, rgb, depth)
        if not mask:
            return observation
        renderer.enable_segmentation_rendering()
        seg = renderer.render().copy()
        renderer.disable_segmentation_rendering()
        ids = np.flatnonzero(m.geom_bodyid == m.body("object").id)
        obj = (seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], ids)
        return observation, obj
