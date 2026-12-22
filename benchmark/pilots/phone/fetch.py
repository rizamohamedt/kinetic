"""Download only the ten selected Record3D files from the public release."""

import argparse
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "a285cd1249fe9762085713a1c796ab68b1810ac2"
BASE = "https://huggingface.co/datasets/CaryxAI/everyday-manipulation-3d-raw"
DIGEST = "2e8d6de1c68b136d6e2fae6566a7ece74a7f4c399422be2134c8d1eec359f0c5"
FLAGS = ("faces_visible", "other_people_visible", "screens_or_documents_visible")
MANIFEST = Path(__file__).with_name("manifest.csv")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1_000_000), b""):
            h.update(block)
    return h.hexdigest()


def selected(cache):
    index = cache / "index.csv"
    if sha(index) != DIGEST:
        raise ValueError("Unexpected index digest")
    with index.open(encoding="utf-8") as f:
        clips = [
            r
            for r in csv.DictReader(f)
            if all(r[k] == "False" for k in FLAGS) and int(r["n_frames"]) >= 81
        ]
    sessions = {}
    for r in sorted(clips, key=lambda r: (int(r["size_bytes"]), r["clip_id"])):
        sessions.setdefault(r["episode_id"], r)
    return list(sessions.values())[:10]


def get(path, url, size):
    tmp = path.with_suffix(".part")
    if path.exists() and path.stat().st_size == size:
        return
    cmd = [
        "curl",
        "--disable",
        "--silent",
        "--show-error",
        "--fail",
        "--location",
        "--limit-rate",
        "430000",
        "--max-filesize",
        str(size),
        "--connect-timeout",
        "30",
        "--max-time",
        "900",
        "--retry",
        "2",
        "--retry-delay",
        "4",
        "--continue-at",
        "-",
        "-o",
        str(tmp),
        url,
    ]
    subprocess.run(cmd, check=True)
    if tmp.stat().st_size != size:
        raise ValueError("Incorrect file length")
    tmp.replace(path)


def clipfile(cache, row):
    return cache / (row["clip_id"] + ".r3d")


def inventory(cache):
    for r in selected(cache):
        out = {
            key: r[key]
            for key in (
                "clip_id",
                "file",
                "episode_id",
                "task",
                "device",
                "orientation",
                "fps",
                "n_frames",
                "size_bytes",
            )
        }
        out["sha256"] = sha(clipfile(cache, r))
        yield out


def download(cache):
    cache.mkdir(parents=True, exist_ok=True)
    get(cache / "index.csv", f"{BASE}/raw/{REV}/index.csv", 667225)
    jobs = []
    with ThreadPoolExecutor(3) as pool:
        for r in selected(cache):
            jobs.append(
                pool.submit(
                    get,
                    clipfile(cache, r),
                    f"{BASE}/resolve/{REV}/{r['file']}",
                    int(r["size_bytes"]),
                )
            )
        for r, job in zip(selected(cache), jobs):
            job.result()
            print(r["clip_id"], r["size_bytes"], flush=True)


def verify(cache):
    with MANIFEST.open(encoding="utf-8") as f:
        expected = list(csv.DictReader(f))
    if list(inventory(cache)) != expected:
        raise ValueError("Selection or file digest differs from recording manifest")
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    path = cli.parse_args().cache.resolve()
    if path.is_relative_to(Path(__file__).resolve().parent):
        cli.error("Use a cache outside this kit")
    download(path)
    print("Verified", len(verify(path)), "recordings")
