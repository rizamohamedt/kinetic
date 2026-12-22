"""Build a Panda tabletop MuJoCo model.

The bundled Panda files are unmodified. Runtime changes place the hand TCP
at the centres of the pads, simplify the two contact faces, retune joint
servos, compensate robot gravity and fit two independent finger actuators.
All objects are free rigid bodies except the table and fixed receptacle.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import LINKS

PANDA = Path(__file__).resolve().parent / "panda"
TCP_OFFSET = 0.0584 + 0.0445
CONTACT = {"solref": "0.005 1", "solimp": "0.96 0.995 0.001", "condim": "4"}


def vec(values):
    return " ".join(f"{float(v):.11g}" for v in values)


def rgb(hexcode):
    return vec([int(hexcode[i : i + 2], 16) / 255 for i in (1, 3, 5)] + [1])


def _insert_object(world, item, config):
    kind = item["kind"]
    name = item["name"]
    width, depth, height = item["size"]
    r = width * 0.5
    h = height * 0.5
    body = ET.SubElement(world, "body", name=name, pos=vec(item["pose"][:3]))
    if name != "goal":
        ET.SubElement(body, "freejoint", name=f"{name}_free")
        mass = config["mass"] if name == "object" else 0.075
        # Approximate the mug's inertia with a thin cylindrical shell.
        if kind == "block":
            inertia = (
                np.array([depth**2 + height**2, width**2 + height**2, width**2 + depth**2]) * mass / 12
            )
        else:
            factor = 1.0 if kind == "mug" else 0.5
            ii = mass * (factor * r * r / 2 + height * height / 12)
            inertia = [ii, ii, mass * factor * r * r]
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass), diaginertia=vec(inertia))
    rgba = rgb(item["hex"])

    def shape(typ, size, pos, *, yaw=0.0, rgba=rgba, **kw):
        return ET.SubElement(
            body,
            "geom",
            type=typ,
            size=vec(size),
            pos=vec(pos),
            euler=vec([0, 0, yaw]),
            rgba=rgba,
            **CONTACT,
            **kw,
        )

    def cup(diameter, H, bottom, thickness, n):
        # Closed bottom + ring of physical wall segments. Segment overlap
        # prevents thin gaps and gives every contact a real collision surface.
        radius = diameter / 2
        shape("cylinder", [radius, bottom / 2], [0, 0, (bottom - H) / 2])
        rho = radius - thickness / 2
        for i in range(n):
            angle = i * math.tau / n
            xy = [rho * math.cos(angle), rho * math.sin(angle)]
            shape(
                "box",
                [thickness / 2, radius * math.tan(math.pi / n), (H - bottom) / 2],
                [*xy, bottom / 2],
                yaw=angle,
            )

    if kind == "bowl":
        cup(width, height, 0.006, 0.006, 36)
    elif kind in ("bin", "tray"):
        t = 0.006
        shape("box", [r, depth / 2, t / 2], [0, 0, t / 2 - h])
        for sign in (-1, 1):
            shape("box", [t / 2, depth / 2, (height - t) / 2], [sign * (r - t / 2), 0, t / 2])
            shape("box", [r - t, t / 2, (height - t) / 2], [0, sign * (depth / 2 - t / 2), t / 2])
    elif kind == "mug":
        cup(width, height, 0.004, 0.003, 24)
        for sign in (-1, 1):
            shape("box", [0.013, 0.003, 0.003], [r + 0.013, 0, sign * 0.017])
        shape("box", [0.003, 0.003, 0.014], [r + 0.023, 0, 0])
    elif kind in ("block", "pedestal"):
        shape("box", [r, depth / 2, h], [0, 0, 0])
    else:
        shape("cylinder", [r, h], [0, 0, 0])


def _render_config(root, world, scene):
    cam = scene["camera"]
    c2w = np.asarray(cam["camera_to_world"])
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(cam["width"]), offheight=str(cam["height"]))
    ET.SubElement(visual, "quality", shadowsize="1536", offsamples="4")
    ET.SubElement(visual, "map", znear="0.02", zfar="3.", shadowscale="0.7")
    ET.SubElement(
        visual, "headlight", ambient=".38 .38 .39", diffuse=".20 .20 .21", specular=".025 .025 .025"
    )
    ET.SubElement(root, "statistic", center=".34 0 .12", extent="1.35")
    ET.SubElement(
        world,
        "camera",
        name="observer",
        pos=vec(cam["eye"]),
        fovy=str(cam["fovy"]),
        xyaxes=vec([*c2w[:3, 0], *-c2w[:3, 1]]),
    )
    if "wrist_camera" in scene:
        wrist = scene["wrist_camera"]
        c2h = np.asarray(wrist["camera_to_hand"])
        hand = world.find(".//body[@name='hand']")
        ET.SubElement(
            hand,
            "camera",
            name="wrist",
            pos=vec(c2h[:3, 3]),
            fovy=str(wrist["fovy"]),
            xyaxes=vec([*c2h[:3, 0], *-c2h[:3, 1]]),
        )
    ET.SubElement(
        world,
        "light",
        pos=".68 -.62 1.35",
        dir="-.24 .5 -1",
        type="directional",
        diffuse=".35 .34 .32",
        specular=".06 .06 .06",
        castshadow="true",
    )
    ET.SubElement(
        world,
        "light",
        pos=".45 .55 .9",
        dir="-.1 -.55 -1",
        type="directional",
        diffuse=".24 .25 .27",
        specular=".04 .04 .04",
        castshadow="false",
    )
    ET.SubElement(
        world,
        "geom",
        type="plane",
        name="floor",
        pos="0 0 -.68",
        size="0 0 .1",
        rgba=".63 .67 .69 1",
        contype="0",
        conaffinity="0",
    )


def build(config: dict, scene: dict, render: bool):
    root = ET.parse(PANDA / "panda.xml").getroot()
    root.find("compiler").set("meshdir", str(PANDA / "assets"))
    nsub = max(1, round(600 / config["fps"]))
    option = root.find("option")
    option.attrib.update(
        timestep=str(1 / (nsub * config["fps"])),
        cone="elliptic",
        impratio="40",
        iterations="40",
        tolerance="1e-9",
    )
    world = root.find("worldbody")
    for name in LINKS[1:]:
        body = world.find(f".//body[@name='{name}']")
        body.set("gravcomp", "1")
        if name == "hand":
            ET.SubElement(
                body, "site", name="tcp", pos=vec([0, 0, TCP_OFFSET]), size=".002", rgba="0 0 0 0"
            )
        if name.endswith("finger"):
            for geom in list(body.findall("geom")):
                if geom.get("class", "").startswith("fingertip_pad_collision"):
                    body.remove(geom)
            # Simulated rubber contact faces. MuJoCo uses the higher
            # priority surface's friction, making the slider authoritative.
            ET.SubElement(
                body,
                "geom",
                name=name + "_pad",
                type="box",
                group="3",
                size=".0085 .0025 .009",
                pos="0 .0025 .0445",
                priority="2",
                friction=f"{config['friction']} .005 .0001",
                **CONTACT,
            )
            for geom in body.findall("geom[@class='collision']"):
                geom.attrib.update(priority="2", friction=f"{config['friction']} .005 .0001", **CONTACT)
    for tag in ("tendon", "equality", "keyframe"):
        root.remove(root.find(tag))
    actuators = root.find("actuator")
    actuators.remove(actuators.find("general[@name='actuator8']"))
    for i, actuator in enumerate(actuators.findall("general")):
        kp = [4500, 4500, 3500, 3500, 2000, 2000, 2000][i]
        kd = [140, 155, 110, 95, 40, 40, 35][i]
        actuator.attrib.update(gainprm=str(kp), biasprm=f"0 {-kp} {-kd}")
    for i in (1, 2):
        ET.SubElement(
            actuators,
            "position",
            name=f"jaw{i}",
            joint=f"finger_joint{i}",
            kp="1000" if config.get("grip") == "precision" else "850",
            kv="25" if config.get("grip") == "precision" else "17",
            forcerange="-22 22",
            ctrlrange="0 0.04",
        )
    # Compiling the visual meshes dominates CPU-only rollouts. The explicit
    # inertias and all collision meshes are identical with rendering disabled.
    if not render:
        for body in world.iter("body"):
            for g in list(body.findall("geom[@class='visual']")):
                body.remove(g)
        used = {g.get("mesh") for g in world.iter("geom")}
        assets = root.find("asset")
        for mesh in list(assets.findall("mesh")):
            if mesh.get("name", Path(mesh.get("file")).stem) not in used:
                assets.remove(mesh)
    # Include the same table, vessel and object collision geometry in both modes.
    table = scene["table"]
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos=vec(table["pos"]),
        size=vec(np.asarray(table["size"]) * 0.5),
        rgba=".60 .56 .49 1",
        **CONTACT,
    )
    for item in scene["objects"]:
        _insert_object(world, item, config)
    # Same static camera in both modes, even if not rendered.
    _render_config(root, world, scene)
    if render:
        if scene["room"] == "kitchen":
            from .kitchen import apply_texture, decorate

            decorate(root, world)
        else:
            from .workroom import apply_texture, decorate

            decorate(root, world, scene["room"])
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if render:
        apply_texture(m)
    return m, nsub
