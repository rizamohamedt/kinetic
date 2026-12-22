"""Build the static Panda physics module using Kinetic's collision-model source."""
import base64
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import numpy as np
from studio_engine import scene, world

OUT = HERE / "dist"
OUT.mkdir(exist_ok=True)
pkg = HERE / "node_modules/@mujoco/mujoco"
version = metadata.version("mujoco")
if json.loads((pkg / "package.json").read_text())["version"] != version:
    raise ValueError("MuJoCo Python and JS versions must match")
for filename in ["mujoco.js", "mujoco.wasm"]:
    shutil.copyfile(pkg / filename, OUT / filename)
for filename in ["LICENSE", "LICENSES_THIRD_PARTY.md"]:
    dist = metadata.distribution("mujoco")
    path = next(dist.locate_file(f) for f in dist.files if str(f).endswith("/licenses/" + filename))
    shutil.copyfile(path, OUT / ("MuJoCo-" + filename))
shutil.copyfile(world.PANDA / "LICENSE", OUT / "Panda-LICENSE")
shutil.copyfile(ROOT / "LICENSE", OUT / "LICENSE")

# Capture the exact MJCF supplied by world.build before MuJoCo compiles it.
cfg = scene.normalize({"wrist": True, "distractors": 0})
layout = scene.describe(cfg)
capture = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=lambda xml: xml))
with patch.object(world, "mj", capture):
    xml, nsub = world.build(cfg, layout, False)
tree = ET.fromstring(xml)
tree.find("compiler").attrib.pop("meshdir")
assets = {}
for mesh in tree.findall("asset/mesh"):
    filename = mesh.get("file")
    assets[filename] = base64.b64encode((world.PANDA / "assets" / filename).read_bytes()).decode()
for geom in tree.findall(".//geom[@priority='2']"):
    geom.set("friction", "@FRICTION@ .005 .0001")
for actuator in tree.findall("actuator/position"):
    actuator.set("kp", "@KP@")
    actuator.set("kv", "@KV@")
bodies = tree.find("worldbody")
for name in ["object", "goal"]:
    bodies.remove(bodies.find(f"body[@name='{name}']"))
ET.SubElement(bodies, "items")
xml = ET.tostring(tree, encoding="unicode").replace("<items />", "@ITEMS@")

templates = {}
for kind in scene.DIMS:
    name = "object" if kind in ("mug", "block", "cylinder") else "goal"
    item = scene._item(name, kind, "red", [0, 0])
    worldbody = ET.Element("worldbody")
    world._insert_object(worldbody, item, cfg)
    body = worldbody.find("body")
    body.set("pos", "@POS@")
    body.set("name", "@NAME@")
    if name == "object":
        body.find("freejoint").set("name", "@NAME@_free")
        inertial = body.find("inertial")
        inertial.set("diaginertia", "@INERTIA@")
        inertial.set("mass", "@MASS@")
    for geom in body.findall("geom"):
        geom.set("rgba", "@RGBA@")
    templates[kind] = {"item": item, "xml": ET.tostring(body, encoding="unicode")}

# Reproduce PCG64 positions with the same RNG consumption for the three
# possible palette lengths. Store initial-condition noise only, never outcomes.
def noise(seed):
    rng = np.random.default_rng(seed)
    offsets = list(range(4))
    xy = rng.uniform(-1, 1, 4).tolist()
    rng.shuffle(offsets)
    variants = []
    for size in range(4, 7):
        generator = np.random.default_rng(0)
        generator.bit_generator.state = rng.bit_generator.state
        palette = list(range(size))
        generator.shuffle(palette)
        variants.append([palette, generator.uniform(-1, 1, 11).tolist()])
    return [xy, offsets, variants]

pack = dict(version=version, assets=assets, xml=xml, defaults=cfg, colors=scene.COLORS,
            scene=layout, nsub=nsub, templates=templates, noise=[noise(i) for i in range(1000)])
pack["defaults"]["distractors"] = scene.DEFAULTS["distractors"]
(OUT / "model.js").write_text("export default " + json.dumps(pack, separators=(",", ":")) + ";\n")
for filename in ["browserPhysics.js", "planner.js", "NOTICE.md"]:
    shutil.copyfile(HERE / filename, OUT / filename)
print("Prepared MuJoCo", version, "with", len(assets), "Panda collision meshes in", OUT)
