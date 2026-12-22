"""Build a headless CPU archive from Kinetic without copying local caches."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def files():
    paths = {
        "LICENSE",
        "robots_lab/__init__.py",
        "robots_lab/common.py",
        "robots_lab/mobile.py",
        "control_lab/grip.py",
        "studio_engine/panda/LICENSE",
        "studio_engine/panda/panda.xml",
    }
    paths.update(
        "studio_engine/" + p
        for p in (
            "__init__.py",
            "engine.py",
            "planner.py",
            "world.py",
            "scene.py",
            "NOTICES.md",
            "robot_glb.py",
        )
    )
    for directory in ("rl", "robots_lab/rover_rl", "control_lab/grip_rl"):
        base = ROOT / directory
        for pattern in (
            "*.py",
            "README.md",
            "requirements.txt",
            "results/**/*.csv",
            "results/**/*.json",
        ):
            paths.update(p.relative_to(ROOT).as_posix() for p in base.glob(pattern))
    model = ET.parse(ROOT / "studio_engine/panda/panda.xml")
    used = {g.get("mesh") for g in model.findall(".//geom[@class='collision']")}
    for mesh in model.findall("asset/mesh"):
        name = mesh.get("file")
        if mesh.get("name", Path(name).stem) in used:
            paths.add("studio_engine/panda/assets/" + name)
    blobs = {p: (ROOT / p).read_bytes() for p in paths}
    for filename in ("requirements.txt", "README.md"):
        blobs[filename] = blobs["rl/" + filename]
    rover = json.loads(blobs["robots_lab/rover_rl/results/summary.json"])["selected"]
    config = {
        "name": "kinetic-rl",
        "control_hz": 20,
        "rover": json.loads(
            blobs[
                f"robots_lab/rover_rl/results/run{int(rover.removeprefix('ars'))}/checkpoint.json"
            ]
        ),
        "gripper": json.loads(blobs["control_lab/grip_rl/results/policy.json"])[
            "selected"
        ],
    }
    blobs["config.json"] = (json.dumps(config, indent=2) + "\n").encode()
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    blobs["manifest.json"] = (
        json.dumps(hashes, indent=2, sort_keys=True) + "\n"
    ).encode()
    return blobs


def build(target):
    with zipfile.ZipFile(target, "x") as z:
        for name, data in sorted(files().items()):
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100644 << 16
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output)
