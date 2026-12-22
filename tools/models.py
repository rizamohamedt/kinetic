"""Build independent model folders from source and smoke-test each in isolation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".derived" / "models"
NAMES = ("kinetic-sprint", "kinetic-parallax", "kinetic-workstation",
         "kinetic-lidar", "kinetic-so101")


def check_card(content, folder):
    """Reject dangling local links after flattening the source tree."""
    body = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
    for link in re.findall(r'\]\(([^\s)]+)\)|(?:href|src)="([^"]+)"', body):
        target = (link[0] or link[1]).split("#")[0]
        if not target or target.startswith("https://"):
            continue
        path = (folder / target).resolve()
        if not path.is_relative_to(folder.resolve()) or not path.is_file():
            raise ValueError(f"Missing package link in {folder.name}: {target}")


def build(name):
    recipe = ROOT / "hub" / name
    sources = [recipe / rel for rel in ("README.md", "config.json", "run.py", "requirements.txt", "demo.gif")]
    sources += [ROOT / "LICENSE", ROOT / "web" / "kinetic.png"]
    sources += [ROOT / line.strip() for line in (recipe / "files.txt").read_text().splitlines()
                if line.strip() and not line.startswith("#")]
    assert len({src.name for src in sources}) == len(sources)
    json.loads((recipe / "config.json").read_text())
    BUILD.mkdir(exist_ok=True, parents=True)
    out = BUILD / name
    with tempfile.TemporaryDirectory(dir=BUILD) as root:
        folder = Path(root) / name
        folder.mkdir()
        for src in sources:
            assert src.resolve().is_relative_to(ROOT) and (src.name == "LICENSE" or src.suffix in {
                ".cpp", ".py", ".h", ".md", ".json", ".csv", ".txt", ".png", ".gif"})
            shutil.copyfile(src, folder / src.name)
        card = folder / "README.md"
        content = card.read_text().replace('src="../../web/kinetic.png"', 'src="kinetic.png"')
        for src in sources:
            content = content.replace("](../../"+src.relative_to(ROOT).as_posix()+")", "](./"+src.name+")")
        check_card(content, folder)
        card.write_text(content)
        hashes = {f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir())}
        (folder / "manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
        test = shutil.copytree(folder, Path(root) / "test")
        subprocess.run([sys.executable, "run.py", "--demo", "--output", "frames.npy"],
                       cwd=test, check=True, timeout=90)
        frames = np.load(test / "frames.npy", allow_pickle=False)
        if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 2 or frames.dtype != np.uint8:
            raise ValueError(f"Unexpected output tensor for {name}")
        if np.array_equal(frames, np.broadcast_to(frames[0], frames.shape)):
            raise ValueError(f"No motion in {name} demo")
        if out.exists():
            shutil.rmtree(out)
        folder.rename(out)
        print(name, frames.shape, len(hashes), "files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=NAMES)
    args = parser.parse_args()
    for model in ([args.only] if args.only else NAMES):
        build(model)
