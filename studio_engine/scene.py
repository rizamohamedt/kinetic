"""Seeded tabletop geometry. Distances in m, poses in World XYZ + XYZW."""

from __future__ import annotations

from math import radians, tan

import numpy as np

LINKS = [f"link{i}" for i in range(8)] + ["hand", "left_finger", "right_finger"]
PHASES = ["approach", "descend", "grasp", "lift", "transfer", "lower", "release", "retreat", "settle"]
COLORS = {
    "red": "#D84938",
    "blue": "#3479CA",
    "green": "#319970",
    "yellow": "#F2BE3D",
    "orange": "#F38436",
    "purple": "#8354CD",
    "white": "#EEF0EE",
    "black": "#333942",
    "pink": "#E16C95",
    "teal": "#189FA9",
    "gray": "#A8AEA9",
    "brown": "#94603E",
}
DIMS = {
    "mug": [0.054, 0.054, 0.066],
    "block": [0.048] * 3,
    "cylinder": [0.05, 0.05, 0.06],
    "bowl": [0.18, 0.18, 0.042],
    "bin": [0.18, 0.18, 0.06],
    "tray": [0.18, 0.18, 0.024],
    "pedestal": [0.132, 0.132, 0.072],
}
DEFAULTS = {
    "seed": 0,
    "grip": "standard",
    "object": "mug",
    "color": "red",
    "goal": "bowl",
    "goal_color": "white",
    "direction": "left_to_right",
    "distractors": 2,
    "fps": 20,
    "width": 320,
    "height": 240,
    "mass": 0.08,
    "friction": 1.5,
    "variation": 0.6,
    "prompt": "",
    "wrist": False,
    "room": "kitchen",
}


def normalize(config: dict) -> dict:
    c = {**DEFAULTS, **config}
    for key, possible in [
        ("grip", ("standard", "firm", "precision")),
        ("object", ("mug", "block", "cylinder")),
        ("goal", ("bowl", "bin", "tray", "pedestal")),
        ("room", ("kitchen", "lab", "warehouse")),
        ("color", COLORS),
        ("goal_color", COLORS),
        ("direction", ("left_to_right", "right_to_left")),
    ]:
        if c[key] not in possible:
            raise ValueError(f"Invalid {key}: {c[key]!r}, choose from {', '.join(possible)}")
    for key, lo, hi in [
        ("seed", 0, 2**53 - 1),
        ("distractors", 0, 4),
        ("fps", 5, 60),
        ("width", 64, 1920),
        ("height", 64, 1080),
        ("mass", 0.005, 2.0),
        ("friction", 0.001, 5.0),
        ("variation", 0, 1),
    ]:
        cast = int if isinstance(DEFAULTS[key], int) else float
        value = cast(c[key])
        if value != float(c[key]) or not lo <= value <= hi:
            raise ValueError(f"{key} must be in [{lo}, {hi}]")
        c[key] = value
    return c


def _item(name, kind, color, xy):
    size = DIMS[kind].copy()
    item = {
        "name": name,
        "kind": kind,
        "color": color,
        "hex": COLORS[color],
        "size": size,
        "pose": [float(xy[0]), float(xy[1]), size[2] / 2, 0.0, 0.0, 0.0, 1.0],
    }
    if kind in ("bowl", "bin", "tray"):
        item["wall"] = 0.006
    if kind == "pedestal":
        item["wall"] = 0.0
        item["support_height"] = size[2]
    if kind == "mug":
        item["handle"] = {"extension": 0.026, "height": 0.04, "thickness": 0.006}
    return item


def describe(config: dict) -> dict:
    """Return JSON-ready geometry, object order, segmentation IDs and camera calibration."""
    c = normalize(config)
    rng = np.random.default_rng(c["seed"])
    variation = c["variation"]

    def perturb(base, scale):
        return np.asarray(base) + rng.uniform(-1, 1, len(scale)) * np.asarray(scale) * variation

    side = 1 if c["direction"] == "left_to_right" else -1
    start = perturb([0.45, -0.16 * side], [0.045, 0.038])
    goal = perturb([0.45, 0.16 * side], [0.045, 0.038])
    items = [
        _item("object", c["object"], c["color"], start),
        _item("goal", c["goal"], c["goal_color"], goal),
    ]
    palette = [k for k in list(COLORS)[:6] if k not in (c["color"], c["goal_color"])]
    offsets = [[0.63, -0.24], [0.275, 0.255], [0.275, -0.255], [0.63, 0.24]]
    if variation > 0:
        rng.shuffle(offsets)
        rng.shuffle(palette)
    for i, xy in enumerate(offsets[: c["distractors"]]):
        kind = ("cylinder", "block")[i % 2]
        items.append(_item(f"distractor{i}", kind, palette[i], perturb(xy, [0.015, 0.026])))
    for i, item in enumerate(items):
        item["segment"] = i + 3
    eye = perturb([1.04, 0.105, 0.58], [0.035, 0.095, 0.03])
    look = np.array([0.407, 0, 0.11])
    z = eye - look
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1], z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    fovy = 42.0
    w, h = c["width"], c["height"]
    f = h / (2 * tan(radians(fovy) / 2))
    # OpenCV frame convention in calibration. MuJoCo cameras use (x, -y, -z).
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack((x, -y, -z), axis=1)
    c2w[:3, 3] = eye
    camera = {
        "eye": eye.tolist(),
        "target": look.tolist(),
        "fovy": fovy,
        "width": w,
        "height": h,
        "camera_to_world": c2w.tolist(),
        "intrinsics": [[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]],
        "convention": "OpenCV +x right, +y down, +z forward",
    }
    scene = {
        "room": c["room"],
        "table": {"size": [1.02, 0.98, 0.055], "pos": [0.34, 0, -0.0275]},
        "objects": items,
        "links": LINKS.copy(),
        "phases": PHASES.copy(),
        "camera": camera,
        "fps": c["fps"],
        "segments": {
            "background": 0,
            "table": 1,
            "robot": 2,
            **{x["name"]: x["segment"] for x in items},
        },
    }
    if c["wrist"]:
        pos = np.array([0.075, 0, 0.048])
        forward = np.array([0, 0, 0.119]) - pos
        forward /= np.linalg.norm(forward)
        right = np.array([0, -1, 0])
        down = np.cross(forward, right)
        c2h = np.eye(4)
        c2h[:3, :3] = np.stack((right, down, forward), axis=1)
        c2h[:3, 3] = pos
        f = h / (2 * tan(radians(82) / 2))
        scene["wrist_camera"] = {
            "width": w,
            "height": h,
            "fovy": 82,
            "camera_to_hand": c2h.tolist(),
            "intrinsics": [[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]],
            "convention": camera["convention"],
        }
    return scene
