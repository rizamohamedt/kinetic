"""Export articulated furniture as standalone MJCF. Dimensions are in cm."""

import argparse
from itertools import product
from pathlib import Path

FAMILIES = ("drawer", "cabinet", "chest", "sliding-door")
CATALOGUE = {
    f"{kind}-{w}x{d}x{h}": (kind, w, d, h)
    for kind, w, d, h in product(
        FAMILIES, range(35, 81, 5), range(30, 66, 5), range(25, 66, 5)
    )
}


def resolve(prompt):
    parts = prompt.strip().lower().split()
    if len(parts) != 2 or parts[0] not in ("open", "close"):
        raise ValueError("Use open or close followed by a catalogue ID")
    if parts[1] in FAMILIES:
        raise ValueError("Specify width, depth and height in centimetres")
    if parts[1] not in CATALOGUE:
        raise ValueError("Unknown asset ID")
    return parts[1], parts[0] == "open"


def scene(key, opened):
    kind, w, d, h = CATALOGUE[key]
    x, y, z = w / 200, d / 200, h / 200

    def box(a, b, c, u, v, t, material="wood"):
        return f'<geom type="box" pos="{a} {b} {c}" size="{u} {v} {t}" material="{material}"/>'

    shell = box(0, 0, 0.006, x, y, 0.006) + box(0, y - 0.006, z, x, 0.006, z)
    for side in (-1, 1):
        shell += box(side * (x - 0.006), 0, z, 0.006, y, z)
    axis = "0 -1 0"
    mode = "slide"
    pivot = (0, -y - 0.012, z)
    stop = 1.5 * y
    face = box(0, 0, 0, x, 0.01, z, "paint")
    handle = box(0, -0.03, 0, 0.055, 0.012, 0.012, "metal") + box(
        0, -0.015, 0, 0.012, 0.01, 0.01, "metal"
    )
    if kind == "chest":
        shell += box(0, -y + 0.006, z, x, 0.006, z)
        pivot = (0, y, 2 * z + 0.012)
        mode, axis, stop = "hinge", "-1 0 0", 1.25
        leaf = box(0, -y, 0, x, y, 0.01, "paint") + box(
            0, -2 * y + 0.025, 0.022, 0.055, 0.012, 0.012, "metal"
        )
    else:
        shell += box(0, 0, 2 * z - 0.006, x, y, 0.006)
        if kind == "drawer":
            leaf = face + handle + box(0, y, -z + 0.026, x - 0.02, y - 0.012, 0.008)
            for side in (-1, 1):
                leaf += box(side * (x - 0.027), y, 0, 0.007, y - 0.012, z - 0.025)
            leaf += box(0, 2 * y - 0.022, 0, x - 0.02, 0.008, z - 0.025)
        elif kind == "cabinet":
            mode, axis, stop = "hinge", "0 0 -1", 1.35
            pivot = (-x, -y - 0.012, z)
            leaf = box(x, 0, 0, x, 0.01, z, "paint") + box(
                2 * x - 0.045, -0.022, 0, 0.012, 0.012, 0.04, "metal"
            )
        else:
            axis, stop = "1 0 0", 1.8 * x
            leaf = face + handle
    start, end = (0, stop) if opened else (stop, 0)
    pos = " ".join(map(str, pivot))
    return f"""<mujoco model="{key}">
 <compiler angle="radian"/>
 <option integrator="implicitfast"/>
 <asset>
  <material name="wood" rgba=".49 .31 .19 1"/>
  <material name="paint" rgba=".22 .36 .65 1"/>
  <material name="metal" rgba=".8 .81 .83 1"/>
 </asset>
 <worldbody>
  <body name="frame">{shell}</body>
  <body name="panel" pos="{pos}">
   <joint name="guide" type="{mode}" axis="{axis}" range="0 {stop}" damping="30"/>
   {leaf}
  </body>
 </worldbody>
 <actuator><position name="drive" joint="guide" kp="1400" dampratio="1" inheritrange="1"/></actuator>
 <keyframe><key name="start" qpos="{start}" ctrl="{end}"/></keyframe>
</mujoco>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(scene(*resolve(args.prompt)))
