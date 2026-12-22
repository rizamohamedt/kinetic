"""Lab and warehouse sets. All props are non-colliding background geometry.

Only the material of the existing table changes inside the workspace. The
grid, orientation marks and hazard stripes are in the tabletop texture.
"""

import itertools
import xml.etree.ElementTree as ET
from functools import lru_cache
from math import cos, sin

import numpy as np

_SIZE = 1600


def _v(values):
    return " ".join(str(v) for v in values)


def _color(color):
    return _v([int(color[i : i + 2], 16) / 255 for i in (0, 2, 4)] + [1])


def _piece(world, kind, xyz, half, color, **options):
    ET.SubElement(
        world,
        "geom",
        type=kind,
        size=_v(half),
        pos=_v(xyz),
        rgba=_color(color),
        contype="0",
        conaffinity="0",
        group="1",
        **options,
    )


def _box(world, xyz, half, color):
    _piece(world, "box", xyz, half, color)


def _cyl(world, xyz, r, h, color, face=False):
    extra = {"euler": "0 1.5707963 0"} if face else {}
    _piece(world, "cylinder", xyz, [r, h], color, **extra)


def _lab(world):
    ink, frame, panel, led = "233B40", "9BAEB2", "DFE8E8", "A4FBDA"
    _box(world, [-0.532, 0, 0.34], [0.018, 1.9, 1.4], "91A5A7")
    # Wall panels, an instrument bench and fitted drawers behind the arm.
    for i in range(-5, 6):
        y = 0.365 * i
        _box(world, [-0.503, y, 0.35], [0.009, 0.181, 0.715], "CCD9D9")
        for x, z, h in ((-0.33, -0.35, 0.31), (-0.375, 0.76, 0.24)):
            _box(world, [x, y, z], [0.102, 0.18, h], "D7E0E0")
            _box(world, [x + 0.104, y, z + h - 0.036], [0.004, 0.14, 0.007], ink)
    _box(world, [-0.35, 0, -0.016], [0.14, 1.85, 0.016], frame)
    _box(world, [-0.215, 0, -0.014], [0.009, 1.85, 0.012], ink)
    _box(world, [-0.455, 0, 0.197], [0.03, 1.72, 0.008], "6A8486")
    _box(world, [-0.42, 0, 0.187], [0.008, 1.72, 0.004], "DDFFEF")
    _box(world, [0.34, 0, -0.35], [0.485, 0.46, 0.294], "607274")
    # Scope with a display graticule, two traces, control cluster and feet.
    x, y = -0.276, -0.315
    _box(world, [x - 0.076, y, 0.092], [0.074, 0.151, 0.081], panel)
    _box(world, [x, y, 0.097], [0.004, 0.143, 0.067], "B5C7C8")
    _box(world, [x + 0.006, y - 0.042, 0.097], [0.005, 0.09, 0.061], ink)
    _box(world, [x + 0.012, y - 0.042, 0.097], [0.001, 0.084, 0.055], "0A2931")
    for i in range(-3, 4):
        _box(world, [x + 0.0135, y - 0.042 + i * 0.021, 0.097], [0.0003, 0.0004, 0.054], "3F6770")
    for i in range(-2, 3):
        _box(world, [x + 0.0135, y - 0.042, 0.097 + i * 0.021], [0.0003, 0.084, 0.0004], "3F6770")
    for sign, col in ((1, led), (-1, "F4D773")):
        points = []
        for j in range(41):
            z = 0.097 + sign * 0.022 + 0.017 * sin(j * 0.49 + sign * 0.4) + 0.002 * cos(j * 1.1)
            points.append([x + 0.015, y - 0.124 + j * 0.0041, z])
        for a, b in itertools.pairwise(points):
            ET.SubElement(
                world,
                "geom",
                type="capsule",
                fromto=_v(a + b),
                size=".0013",
                rgba=_color(col),
                contype="0",
                conaffinity="0",
                group="1",
            )
    for j in range(3):
        for k in range(2):
            yy = y + 0.069 + 0.046 * k
            zz = 0.051 + j * 0.042
            _cyl(world, [x + 0.008, yy, zz], 0.015, 0.005, ink, True)
            _cyl(world, [x + 0.015, yy, zz], 0.012, 0.006, "F8F7F2" if k else "83B5AE", True)
            _box(world, [x + 0.021, yy, zz + 0.006], [0.001, 0.001, 0.004], ink)
    for sign in (-1, 1):
        _box(world, [x - 0.072, y + 0.108 * sign, 0.006], [0.048, 0.018, 0.006], ink)
    # A test-tube rack with color-coded caps and two reagent bottles.
    x, y = -0.291, 0.267
    _box(world, [x, y, 0.008], [0.053, 0.112, 0.008], "B8D6D2")
    for sign in (-1, 1):
        _box(world, [x, y + sign * 0.106, 0.039], [0.053, 0.006, 0.035], "AACBCB")
    _box(world, [x, y, 0.068], [0.053, 0.111, 0.004], "B6E2DC")
    for row in range(2):
        for j in range(5):
            xx, yy = x + 0.024 - row * 0.048, y - 0.08 + 0.04 * j
            h = 0.109 + row * 0.029
            _cyl(world, [xx, yy, h / 2 + 0.007], 0.012, h / 2 - 0.007, "E8F4F7")
            _cyl(world, [xx, yy, h * 0.31], 0.0124, 0.015, "9ECFD7")
            col = ["3E92A8", "3E92A8", "E7B354", "518880", "518880"][j]
            _cyl(world, [xx, yy, h + 0.005], 0.014, 0.008, col)
    for i, yy in enumerate((0.051, 0.468, 0.58, -0.551)):
        h = 0.137 - 0.019 * (i % 2)
        _cyl(world, [-0.347, yy, h / 2], 0.043, h / 2, "8E5433" if i % 2 else "ECEFF0")
        _cyl(world, [-0.347, yy, h / 2], 0.0435, h * 0.24, "DBE9ED")
        _cyl(world, [-0.347, yy, h + 0.009], 0.026, 0.012, "487D96")
        _box(world, [-0.302, yy, h / 2], [0.001, 0.015, 0.003], ink)


def _warehouse(world):
    steel, orange, plate, paper = "23425D", "EC7B28", "92A2AC", "E5E2D3"
    _box(world, [-0.678, 0, 0.28], [0.028, 1.85, 1.2], "73828E")
    for i in range(-18, 19):
        _box(world, [-0.638, i * 0.085, 0.28], [0.012, 0.012, 1.18], "929FAB")
    _box(world, [0.34, 0, -0.35], [0.46, 0.445, 0.294], "3F5667")
    # Freestanding rack with powder-coated rails and slotted uprights.
    for z in (-0.412, -0.036, 0.225, 0.49, 0.754):
        _box(world, [-0.423, 0, z], [0.173, 1.61, 0.012], plate)
        _box(world, [-0.241, 0, z - 0.009], [0.019, 1.61, 0.026], orange)
        _box(world, [-0.22, 0, z + 0.011], [0.002, 1.61, 0.004], "FCB465")
        for y in (-0.772, -0.25, 0.322, 0.767):
            _box(world, [-0.221, y, z - 0.008], [0.002, 0.039, 0.014], paper)
            for j in (0, 1, 3, 5, 6, 8):
                _box(
                    world, [-0.218, y - 0.027 + 0.006 * j, z - 0.008], [0.001, 0.0015, 0.009], "3E4950"
                )
    for y in (-1.13, -0.565, -0.05, 0.501, 1.13):
        _box(world, [-0.203, y, 0.2], [0.019, 0.018, 0.87], steel)
        _box(world, [-0.182, y - 0.013, 0.2], [0.002, 0.003, 0.87], "385F7D")
        for j in range(-3, 9):
            _box(world, [-0.183, y, 0.055 * j], [0.0015, 0.004, 0.011], "142A3B")

    # Cartons with kraft tape and address labels, plus heavy-duty ribbed totes.
    def carton(y, z, w, h, shade):
        x = -0.286
        _box(world, [x - 0.122, y, z + h / 2], [0.122, w / 2, h / 2], shade)
        _box(world, [x + 0.001, y, z + h - 0.023], [0.001, 0.017, 0.023], "C39764")
        _box(world, [x - 0.122, y, z + h + 0.0006], [0.122, 0.017, 0.0006], "D3A975")
        _box(world, [x + 0.001, y + w * 0.19, z + h * 0.52], [0.001, 0.032, 0.022], paper)
        for k, width in enumerate((0.018, 0.021, 0.014)):
            _box(
                world,
                [x + 0.0025, y + w * 0.19 - 0.006, z + h * 0.52 + 0.011 - 0.008 * k],
                [0.0005, width, 0.0018],
                "61605C",
            )
        for sign in (-1, 1):
            _box(
                world,
                [x + 0.001, y - w * 0.28 + sign * 0.008, z + 0.027],
                [0.001, 0.003, 0.012],
                "6C543D",
            )

    def tote(y, z, w, h, col):
        x = -0.276
        _box(world, [x - 0.12, y, z + h / 2], [0.119, w / 2, h / 2], col)
        _box(world, [x - 0.119, y, z + h - 0.008], [0.129, w / 2 + 0.007, 0.008], "668DAC")
        for j in range(7):
            _box(
                world, [x + 0.001, y + w * (j - 3) / 7, z + h * 0.42], [0.006, 0.004, h * 0.4], "5F829B"
            )
        _box(world, [x + 0.009, y, z + h - 0.041], [0.002, 0.038, 0.011], "172B39")

    for row, z in enumerate((-0.4, -0.024, 0.237, 0.502)):
        if row % 2:
            carton(-0.428, z, 0.206, 0.173, "AE7A4D")
            carton(-0.195, z, 0.217, 0.215, "D1A575")
            tote(0.095, z, 0.211, 0.158, "375C77")
            carton(0.343, z, 0.223, 0.145, "B28454")
            tote(0.711, z, 0.318, 0.18, "375C77")
        else:
            tote(-0.321, z, 0.34, 0.152, "375C77")
            carton(0.108, z, 0.20, 0.169, "D0A272")
            carton(0.34, z, 0.213, 0.218, "C59159")
            carton(0.682, z, 0.226, 0.192, "BE9160")


def decorate(root, world, room):
    assets = root.find("asset")
    ET.SubElement(
        assets,
        "texture",
        name=room + "Top",
        type="2d",
        width=str(_SIZE),
        height=str(_SIZE),
        builtin="flat",
        rgb1=".5 .5 .5",
    )
    ET.SubElement(
        assets,
        "material",
        name=room + "Surface",
        texture=room + "Top",
        texuniform="true",
        texrepeat="1 1",
        shininess=".24",
        specular=".08" if room == "lab" else ".18",
    )
    top = world.find("geom[@name='table']")
    top.attrib.pop("rgba")
    top.set("material", room + "Surface")
    floor = world.find("geom[@name='floor']")
    floor.set("rgba", _color("617677" if room == "lab" else "5F656E"))
    if room == "lab":
        _lab(world)
    else:
        _warehouse(world)


@lru_cache(maxsize=2)
def _surface(room):
    # World-aligned coordinates in metres, with a tile extending 0.50 m
    # either side of the table centre.
    n = _SIZE
    ax = (np.arange(n, dtype="f4") + 0.5) / n - 0.5
    x, y = ax[None, :], ax[:, None]
    rng = np.random.default_rng(473)
    if room == "lab":
        base = np.array([36, 88, 81], dtype="f4")
        grain = 2.0 * rng.standard_normal((n, n), dtype="f4")
        surface = base + grain[:, :, None]

        def line(t, period, span):
            return np.abs(t - period * np.rint(t / period)) < span

        surface[line(x, 0.025, 0.0007) | line(y, 0.025, 0.0007)] += [23, 26, 24]
        surface[line(x, 0.100, 0.0009) | line(y, 0.100, 0.0009)] += [12, 14, 13]
        edge = np.maximum(np.abs(x), np.abs(y))
        surface[np.abs(edge - 0.45) < 0.001] = [117, 169, 157]
        ruler = (np.abs(x) > 0.45) & (np.abs(x) < 0.462) & (np.abs(y) < 0.45) & line(y, 0.010, 0.00065)
        surface[ruler] = [95, 145, 136]
        for sign in (-1, 1):
            for side in (-1, 1):
                radius = np.sqrt((x - sign * 0.399) ** 2 + (y - side * 0.398) ** 2)
                surface[np.abs(radius - 0.013) < 0.001] = [161, 198, 184]
    else:
        base = np.array([133, 142, 149], dtype="f4")
        grain = 5.0 * rng.standard_normal((n, n), dtype="f4") + 3.0 * rng.standard_normal(
            (1, n), dtype="f4"
        )
        surface = base + grain[:, :, None]
        # Stripes are flush markings on the work surface, never obstacles.
        border = ((np.abs(x) > 0.406) & (np.abs(x) < 0.438)) | (
            (np.abs(y) > 0.444) & (np.abs(y) < 0.476)
        )
        surface[border] = [46, 54, 60]
        surface[border & (((x + y) % 0.058) < 0.029)] = [230, 166, 55]
        for xx in (-0.381, 0.381):
            for yy in (-0.417, -0.17, 0.17, 0.417):
                radius = (x - xx) ** 2 + (y - yy) ** 2
                surface[radius < 0.008**2] = [81, 95, 107]
                surface[radius < 0.006**2] = [171, 184, 192]
                surface[(radius < 0.004**2) & (np.abs(x - xx) < 0.001)] = [80, 94, 105]
    return np.clip(surface, 0, 255).astype("u1").ravel()


def apply_texture(model):
    room = "lab" if any(model.texture(i).name == "labTop" for i in range(model.ntex)) else "warehouse"
    idx = model.texture(room + "Top").id
    offset = model.tex_adr[idx]
    pixels = _surface(room)
    model.tex_data[offset : offset + pixels.size] = pixels
