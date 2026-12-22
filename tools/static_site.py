"""Assemble the browser-only Studio in a clean, allowlisted release directory."""
from pathlib import Path
import json
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / ".derived/site"
OUT = ROOT / ".derived/browser"
WEB = ROOT / "web"
RESEARCH = "https://rizamohamed.com/kinetic/"


def document(page):
    text = (WEB / page).read_text()
    # Local readers can navigate into the source tree. The public edition
    # contains the math and study guides but no private repository links.
    text = re.sub(r'<a [^>]*href="https://github\.com/rizamohamedt/kinetic[^"]*"[^>]*>(.*?)</a>',
                  lambda m: m[1] if 'GitHub ↗' not in m[1] else
                  f'<a href="{RESEARCH}">Research ↗</a>', text, flags=re.S)
    return text


def assemble():
    rows = json.loads((DATA / "catalog.json").read_text())
    if len(rows) != 12 or len(json.loads((DATA / "benchmarks.json").read_text())["clips"]) != 360:
        raise ValueError("Run tools/static_data.py with all twelve recordings and the full benchmark.")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "episodes").mkdir()
    for row in rows:
        key = row["id"]
        if not re.fullmatch("[a-z0-9-]+", key):
            raise ValueError(key)
        record = DATA / "episodes" / (key + ".json")
        channels = json.loads(record.read_text())["channels"]
        shutil.copyfile(record, OUT / "episodes" / record.name)
        for v in ("rgb", "wrist_rgb", "robot_rgb", "depth", "segmentation"):
            if v in channels:
                name = f"{key}-{v}.jpg"
                shutil.copyfile(DATA / "episodes" / name, OUT / "episodes" / name)
    for name in ("benchmarks.json", "validation.json", "catalog.json", "fresh.csv",
                 "memory.csv", "standard.csv", "stress.csv", "firm-stress.csv"):
        shutil.copyfile(DATA / name, OUT / name)
    for name in ("kinetic.png", "inter.woff2", "mono.woff2", "panda.glb", "studio.css",
                 "studio.js", "results.css", "doc-revisit.png", "guide.css", "guide.js", "openapi.json"):
        shutil.copyfile(WEB / name, OUT / name)
    index = (WEB / "index.html").read_text().replace("<body>", '<body data-mode="browser">')
    index = index.replace("<span>Studio</span>", '<a href="rl/index.html" style="font-size:14px;color:#145ed1">Rover RL ↗</a>', 1)
    (OUT / "index.html").write_text(index.replace("Local CPU", "Benchmarks"))
    (OUT / "rl").mkdir()
    for name in ("index.html", "drive.css", "drive.js", "engine.js"):
        shutil.copyfile(ROOT / "rl/browser" / name, OUT / "rl" / name)
    (OUT / "results.js").write_text((WEB / "results.js").read_text().replace(
        '"/api/v1/benchmarks"', '"/benchmarks.json"'))
    for page in ("dynamics.html", "geometry.html", "api.html", "results.html"):
        (OUT / page).write_text(document(page))
    # The public guide covers the browser edition only.
    shutil.copyfile(ROOT / "deploy/static/guide.html", OUT / "guide.html")
    card = (ROOT / "deploy/static/README.md").read_text()
    (OUT / "README.md").write_text(card.replace('src="../../web/kinetic.png"', 'src="kinetic.png"'))
    shutil.copyfile(ROOT / "deploy/static/preview.png", OUT / "preview.png")
    shutil.copyfile(ROOT / "LICENSE", OUT / "LICENSE")
    (OUT / "physics").mkdir()
    for name in ("LICENSE", "MuJoCo-LICENSE", "MuJoCo-LICENSES_THIRD_PARTY.md", "NOTICE.md",
                 "Panda-LICENSE", "browserPhysics.js", "model.js", "mujoco.js", "mujoco.wasm", "planner.js"):
        shutil.copyfile(ROOT / "wasm/dist" / name, OUT / "physics" / name)
    (OUT / "licenses").mkdir()
    for path in (ROOT / "licenses").iterdir():
        if path.suffix in {".md", ".txt"}:
            shutil.copyfile(path, OUT / "licenses" / path.name)
    notices = (ROOT / "studio_engine/NOTICES.md").read_text().replace("[world.py](world.py)", "`world.py`")
    notices = notices.replace("](panda/LICENSE)", "](../physics/Panda-LICENSE)")
    notices = notices.replace("[robot_glb.py](robot_glb.py)", "`robot_glb.py`")
    (OUT / "licenses/panda.md").write_text(notices)
    shutil.copyfile(ROOT / ".derived/episodes/NOTICE.md", OUT / "NOTICE.md")
    for asset in ("Panda", "SO101"):
        f = f"licenses/{asset}-APACHE-2.0.txt"
        shutil.copyfile(ROOT / ".derived/episodes" / f, OUT / f)
    print("Browser Studio ready in", OUT)


if __name__ == "__main__":
    assemble()
