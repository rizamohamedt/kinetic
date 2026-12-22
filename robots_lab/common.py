"""Shared geometry and state logging for parameterized MuJoCo scenes."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

FPS = 20
SUBSTEPS = 25
DT = 1 / (FPS * SUBSTEPS)
WIDTH, HEIGHT = 320, 240
HERE = Path(__file__).resolve().parent
INK = "202C3B"
SLATE = "42566B"
WHITE = "E9EEF1"
PALE = "C5D5DA"
GOLD = "F5AB26"
CORAL = "F06339"
TEAL = "14A692"
BLUE = "287DD0"
RUBBER = "14202B"


def vec(a):
    return " ".join(f"{float(x):.12g}" for x in a)


def color(code):
    return vec([int(code[i : i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0])


def tag(parent, kind, **params):
    attrs = {}
    for key, val in params.items():
        if val is None:
            continue
        if isinstance(val, (list, tuple, np.ndarray)):
            val = vec(val)
        attrs[key] = str(val)
    return ET.SubElement(parent, kind, attrs)


def geom(parent, kind, pos, size, paint, mass=None, *, physical=False, **kw):
    # Visual-only parts do not affect mass, unless explicitly assigned.
    if not physical:
        kw.update(contype=0, conaffinity=0)
    return tag(
        parent,
        "geom",
        type=kind,
        pos=pos,
        size=size,
        rgba=color(paint),
        mass=0 if mass is None else mass,
        **kw,
    )


def box(parent, pos, half, paint, **kw):
    return geom(parent, "box", pos, half, paint, **kw)


def cylinder(parent, pos, radius, half, paint, **kw):
    return geom(parent, "cylinder", pos, [radius, half], paint, **kw)


def ball(parent, pos, radius, paint, **kw):
    return geom(parent, "sphere", pos, [radius], paint, **kw)


def rod(parent, a, b, radius, paint, **kw):
    return geom(parent, "capsule", None, [radius], paint, fromto=[*a, *b], **kw)


def camera(parent, name, eye, look, fov):
    z = np.subtract(eye, look, dtype=float)
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    tag(parent, "camera", name=name, pos=eye, xyaxes=[*x, *y], fovy=fov)


def base_scene(kind, title, eye, look, fov, extent, root=None):
    if root is None:
        root = ET.Element("mujoco", model=title)
        tag(root, "compiler", angle="radian", autolimits="true")
        tag(root, "option")
        tag(root, "visual")
        tag(root, "asset")
        tag(root, "worldbody")
        tag(root, "actuator")
    opt = root.find("option")
    opt.attrib.update(
        timestep=str(DT),
        integrator="implicitfast",
        cone="elliptic",
        iterations="50",
        impratio="10",
        tolerance="1e-10",
    )
    vis = root.find("visual")
    tag(vis, "global", offwidth=WIDTH, offheight=HEIGHT)
    tag(vis, "quality", shadowsize=1024, offsamples=4, numslices=24, numstacks=16)
    tag(vis, "map", znear=0.006, zfar=6, shadowscale=0.9)
    tag(
        vis,
        "headlight",
        ambient=".30 .30 .31",
        diffuse=".20 .20 .20",
        specular=".07 .07 .08",
    )
    tag(root, "statistic", center=look, extent=extent)
    asset = root.find("asset")
    tag(
        asset,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1=".50 .65 .76",
        rgb2=".93 .95 .96",
        width=64,
        height=384,
    )
    tag(
        asset,
        "texture",
        name="tile",
        type="2d",
        builtin="checker",
        mark="edge",
        rgb1=".74 .74 .72",
        rgb2=".75 .75 .74",
        markrgb=".68 .68 .66",
        width=128,
        height=128,
    )
    tag(
        asset,
        "material",
        name="floor_mat",
        texture="tile",
        texrepeat=[1 / extent * 4] * 2,
        texuniform="true",
        specular=0.08,
        shininess=0.1,
    )
    world = root.find("worldbody")
    camera(world, "observer", eye, look, fov)
    tag(
        world,
        "light",
        type="directional",
        pos=[extent, -extent, 1.5 * extent],
        dir="-.6 .5 -1.7",
        diffuse=".56 .53 .52",
        specular=".12 .11 .10",
        castshadow="true",
    )
    tag(
        world,
        "light",
        type="directional",
        pos=[-extent, extent, extent],
        dir=".4 -.5 -.9",
        diffuse=".20 .21 .23",
        specular=".12 .13 .14",
        castshadow="false",
    )
    tag(
        world,
        "geom",
        name="floor",
        type="plane",
        size="0 0 .1",
        material="floor_mat",
        friction=".9 .003 .0002",
        solref=".005 1",
        solimp=".95 .99 .001",
    )
    return root, world, root.find("actuator")


def compile_scene(root):
    xml = ET.tostring(root, encoding="unicode")
    files = {
        m.get("file"): (HERE / "so101" / "assets" / m.get("file")).read_bytes()
        for m in root.findall("./asset/mesh")
    }
    return mj.MjModel.from_xml_string(xml, assets=files), xml


def smooth(s):
    a = min(max(0.0, s), 1.0)
    return a**3 * (10.0 - 15.0 * a + 6.0 * a * a)


def trace(m, steps):
    return {
        "time": np.arange(steps) / FPS,
        "qpos": np.zeros((steps, m.nq)),
        "qvel": np.zeros((steps, m.nv)),
        "action": np.zeros((steps, m.nu)),
        "ctrl": np.zeros((steps, m.nu)),
        "actuator_force": np.zeros((steps, m.nu)),
        "target": np.zeros((steps, 3)),
        "achieved": np.zeros((steps, 3)),
        "phase": np.zeros(steps, np.uint8),
        "disturbance": np.zeros((steps, 6)),
    }


def log(m, d, buf, i, phase, action, goal, point):
    if abs(d.time - buf["time"][i]) > 1e-7 or not np.isfinite(d.qpos).all():
        raise RuntimeError("Integrator diverged")
    buf["qpos"][i] = d.qpos
    buf["qvel"][i] = d.qvel
    buf["ctrl"][i] = d.ctrl
    buf["actuator_force"][i] = d.actuator_force
    buf["phase"][i] = phase
    buf["action"][i] = action
    buf["target"][i] = goal
    buf["achieved"][i] = point


def advance(m, d, action, interpolate, force=None):
    """Integrate one exposure interval. Recompute constraints at the sample time."""
    if force is not None:
        d.body("torso").xfrc_applied[:] = force
    if interpolate:
        start = d.ctrl.copy()
        delta = (action - start) / SUBSTEPS
        for j in range(1, SUBSTEPS + 1):
            d.ctrl[:] = start + j * delta
            mj.mj_step(m, d)
    else:
        d.ctrl[:] = action
        mj.mj_step(m, d, nstep=SUBSTEPS)
    d.xfrc_applied[:] = 0.0
    mj.mj_forward(m, d)


def normal_force(m, d, j):
    wrench = np.empty(6)
    mj.mj_contactForce(m, d, j, wrench)
    return max(0.0, float(wrench[0]))


def summarize(checks, **metrics):
    checks = {k: bool(v) for k, v in checks.items()}
    return {
        "success": all(checks.values()),
        "checks": checks,
        "metrics": {k: float(v) for k, v in metrics.items()},
    }
