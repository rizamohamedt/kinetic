import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "fcdb9d2138c4152c76a84b9a57b4106b47f89e7b"
ROOT = f"https://huggingface.co/datasets/tonyc54/MemoBench/resolve/{REV}/"


def files():
    items = json.loads((HERE / "files.json").read_text())
    syn = [
        (v["path"].split("/")[-2] + ".tar", v["path"], v["lfs"]["oid"])
        for v in items
        if v["path"].endswith("/frames.tar")
    ]
    assert len(syn) == 196
    check = json.loads((HERE / "checksums.json").read_text())
    real = [
        (k, "Real/" + k[:3] + "/" + k, check[k]) for k in check if k.endswith(".mp4")
    ]
    assert len(real) == 164
    rand = random.Random(1217)
    rand.shuffle(syn)
    rand.shuffle(real)
    return syn, real, check


def get(item, folder):
    name, path, sha = item
    p = folder / name
    temp = folder / (name + ".part")
    for attempt in range(5):
        if not p.exists():
            result = subprocess.run(
                [
                    "curl",
                    "--http1.1",
                    "-C",
                    "-",
                    "--speed-limit",
                    "10000",
                    "--speed-time",
                    "90",
                    "--max-time",
                    "1800",
                    "--connect-timeout",
                    "25",
                    "-fsSL",
                    ROOT + path,
                    "-o",
                    str(temp),
                ],
                check=False,
            )
            if result.returncode:
                if result.returncode in (33, 36):
                    # Server declined the partial request. Retry from the beginning.
                    temp.unlink(missing_ok=True)
                print("RETRY", name, attempt, result.returncode, flush=True)
                time.sleep(6 * (attempt + 1))
                continue
        f = p if p.exists() else temp
        with f.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest == sha:
            if f != p:
                os.replace(f, p)
            return p.stat().st_size
        if f == p:
            raise ValueError("Existing file hash mismatch " + name)
        temp.unlink(missing_ok=True)
        print("Hash mismatch", name, flush=True)
        time.sleep(3)
    raise ValueError("Fetch failed " + name)


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--workers", type=int, default=4)
    arg.add_argument("--part", choices=["Synthetic", "Real", "all"], default="all")
    arg.add_argument("--raw", type=Path, default=Path("raw"))
    arg.add_argument("--limit", type=int)
    a = arg.parse_args()
    a.raw.mkdir(exist_ok=True, parents=True)
    syn, real, check = files()
    tasks = []
    if a.part != "Real":
        tasks += syn
    if a.part != "Synthetic":
        tasks += real

    def one(item):
        if item[0].endswith(".mp4"):
            key = item[0][:3]
            get(
                (
                    key + ".npz",
                    f"Real/{key}/raw/{key}_mapanything.npz",
                    check[key + ".npz"],
                ),
                a.raw,
            )
        return get(item, a.raw)

    start = time.time()
    done = 0
    size = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(one, x): x[0] for x in tasks[: a.limit]}
        for f in concurrent.futures.as_completed(futures):
            try:
                size += f.result()
            except (ValueError, OSError) as ex:
                print("ERROR", ex, flush=True)
                continue
            done += 1
            print(
                done,
                futures[f],
                round(size / 1e9, 3),
                "GB",
                round(time.time() - start, 2),
                "seconds",
                flush=True,
            )

    if done != len(futures):
        raise SystemExit("One or more inputs failed. Rerun to retry missing inputs.")


if __name__ == "__main__":
    main()
