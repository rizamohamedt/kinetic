"""Decorative kitchen geometry and deterministic procedural materials.

All set dressing is visual only, outside the tabletop manipulation area.
The countertop texture is generated in memory. No external images are used.
"""

import xml.etree.ElementTree as ET
from functools import lru_cache
from math import cos, sin

import numpy as np


def _v(a):
    return " ".join(map(str, a))


def decorate(root, world):
    assets = root.find("asset")
    ET.SubElement(
        assets,
        "texture",
        name="oakTexture",
        type="2d",
        width="1024",
        height="1024",
        builtin="flat",
        rgb1=".82 .66 .48",
    )
    ET.SubElement(
        assets,
        "material",
        name="oak",
        texture="oakTexture",
        texuniform="true",
        texrepeat="1 1",
        specular=".07",
        shininess=".21",
    )
    top = world.find("geom[@name='table']")
    top.attrib.pop("rgba")
    top.set("material", "oak")

    def piece(typ, xyz, half, color, angles=None, mat=None):
        args = {
            "type": typ,
            "pos": _v(xyz),
            "size": _v(half),
            "contype": "0",
            "conaffinity": "0",
            "group": "1",
        }
        if mat:
            args.update(material=mat)
        else:
            args.update(rgba=_v([*color, 1]))
        if angles:
            args.update(euler=_v(angles))
        return ET.SubElement(world, "geom", **args)

    def box(xyz, half, col, **kw):
        return piece("box", xyz, half, col, **kw)

    def cyl(xyz, r, h, col):
        return piece("cylinder", xyz, [r, h], col)

    ivory = [0.872, 0.863, 0.816]
    cream = [0.87, 0.84, 0.78]
    ink = [0.19, 0.20, 0.20]
    glaze = [0.27, 0.42, 0.40]
    ochre = [0.66, 0.42, 0.21]
    # Continuous back counter and the wall behind the arm.
    box([-0.337, 0, -0.033], [0.166, 1.85, 0.032], cream)
    box([-0.5, 0, 0.13], [0.025, 1.85, 1.38], [0.64, 0.64, 0.604])
    for row in range(6):
        for j in range(-7, 8):
            y = 0.224 * (j + 0.5 * (row % 2))
            tint = 0.008 * ((11 * row + 7 * j) % 5)
            box(
                [-0.471, y, 0.045 + row * 0.094],
                [0.005, 0.1106, 0.0455],
                [0.81 + tint, 0.845 + tint, 0.825 + tint],
            )
    # Cabinet doors with slim bevel-like edges, kick-board, pulls and counter trim.
    for j in range(-4, 5):
        y = 0.36 * j
        for x, z, h in ((-0.211, -0.372, 0.296), (-0.34, 0.751, 0.235)):
            box([x, y, z], [0.021, 0.178, h], ivory)
            box([x + 0.022, y, z], [0.003, 0.16, h - 0.019], cream)
            box([x + 0.033, y, z + (h - 0.058) * (1 if z < 0 else -1)], [0.007, 0.062, 0.005], ink)
    box([-0.204, 0, -0.041], [0.043, 1.85, 0.027], [0.80, 0.79, 0.736])
    box([0.34, 0, -0.35], [0.48, 0.46, 0.294], cream)
    # Small still life on the back ledge. No decorative props occupy the task area.
    for j, (y, r, h) in enumerate(
        ((-0.285, 0.051, 0.078), (-0.40, 0.043, 0.058), (-0.501, 0.045, 0.085))
    ):
        x = -0.326 + 0.028 * (j % 2)
        cyl([x, y, h], r, h, glaze if j == 2 else ivory)
        cyl([x, y, h * 2 + 0.004], r + 0.001, 0.005, ochre)
        cyl([x, y, h * 2 + 0.011], 0.014, 0.004, [0.49, 0.30, 0.145])
        cyl([x, y, h * 0.31], r + 0.0005, 0.002, ochre)
    # Rounded boards against backsplash.
    for k, (x, y, w, h, col) in enumerate(
        ((-0.43, 0.244, 0.111, 0.175, ochre), (-0.397, 0.115, 0.084, 0.11, [0.795, 0.585, 0.34]))
    ):
        box([x, y, h / 2], [0.009, w, h / 2], col)
        piece("cylinder", [x, y, h], [w, 0.009], col, [0, 1.571, 0])
        box([x, y, h + w], [0.0085, 0.026, 0.053], col)
        piece("cylinder", [x + 0.009, y, h + w + 0.033], [0.007, 0.001], ink, [0, 1.571, 0])
    # Herb pot, stems and curled leaves.
    x, y = -0.281, 0.441
    cyl([x, y, 0.045], 0.057, 0.045, [0.665, 0.392, 0.27])
    cyl([x, y, 0.089], 0.062, 0.008, [0.73, 0.439, 0.29])
    cyl([x, y, 0.096], 0.055, 0.003, [0.23, 0.16, 0.11])
    for j in range(19):
        theta = j * 2.39996
        radius = 0.051 * (0.48 + ((j * 5) % 11) * 0.07)
        xx, yy = x + radius * cos(theta), y + radius * sin(theta)
        h = 0.119 + (j % 6) * 0.012
        leaf = [0.155 + (j % 4) * 0.038, 0.294 + (j % 5) * 0.041, 0.132 + (j % 3) * 0.018]
        piece(
            "ellipsoid",
            [xx, yy, h],
            [0.013, 0.031, 0.046],
            leaf,
            [0.42 * sin(theta), -0.48 * cos(theta), theta],
        )


@lru_cache(maxsize=1)
def _oak():
    n = 1024
    rng = np.random.default_rng(802)
    x, y = np.meshgrid(np.arange(n, dtype="f4"), np.arange(n, dtype="f4"))
    lines = x + 1.3 * np.sin(y * 0.016 + x * 0.079) + 0.55 * np.sin(y * 0.058 - x * 0.019)
    grain = 3.7 * np.sin(lines * 0.78) + 3.1 * np.cos(lines * 1.91)
    grain += 8.0 * rng.normal(size=n).astype("f4")[lines.astype(int) % n]
    grain += 5.4 * rng.normal(size=(n, n)).astype("f4")
    grain += 5 * np.sin(0.23 * lines) + 2 * np.sin(0.053 * lines + 0.018 * y)
    # Long, narrow strips with staggered end joints.
    plank = x.astype(int) // 128
    cross = (y.astype(int) + plank * 367) % 1024
    grain += np.array([3, -4, 9, -3, 2, -4, 1, -4])[plank]
    grain -= 18.0 * ((x % 128 < 1.5) | (cross < 1.5))
    grain -= 4.0 * (cross < 300)
    base = np.array([194, 157, 117], dtype="f4")
    return (
        np.clip(base + grain[:, :, None] * np.array([0.74, 0.81, 0.9], dtype="f4"), 0, 255)
        .astype("u1")
        .ravel()
    )


def apply_texture(model):
    idx = model.texture("oakTexture").id
    offset = model.tex_adr[idx]
    pix = _oak()
    model.tex_data[offset : offset + pix.size] = pix
