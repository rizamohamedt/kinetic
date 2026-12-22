"""Read just four indexed chunks plus a footer per public recording.

Data credit: EMG-1 3-channel dataset, Vineeth Velmurugan, Encord, 2026,
CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
"""

import argparse
import csv
import hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from mcap_subset import ranges

URL = "https://pub-b29550bc5a1c44e08e91624ebf1cb243.r2.dev/"
INDEX = (
    "https://raw.githubusercontent.com/encord-team/EMG-1/main/index/3ch-ego/clips.csv"
)
INDEX_SHA256 = "3621245047f525ed577534aa4b5c3f5b08986273143e799ec2988144f4a0713e"
TAIL_BYTES = 300_000
MANIFEST = Path(__file__).with_name("ranges.csv")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(index):
    """Choose the first, upper median and final eligible clips per station-day."""
    if sha(index) != INDEX_SHA256:
        raise ValueError("Different EMG-1 release index. Expected v1.0.1.")
    with index.open(encoding="utf-8") as fp:
        cases = [
            r
            for r in csv.DictReader(fp)
            if r["split"] == "test" and float(r["duration_s"]) > 250
        ]
    out = []
    for day in sorted({r["station_day"] for r in cases}):
        clips = sorted(
            (r for r in cases if r["station_day"] == day), key=lambda r: r["clip_id"]
        )
        out.extend([clips[0], clips[len(clips) // 2], clips[-1]])
    return out


def filename(cache, r, start, stop):
    return cache / f"{r['clip_id']}-{start}-{stop}.bin"


def download(cache, r, start, stop):
    target = filename(cache, r, start, stop)
    size = stop - start
    if not (0 <= start < stop <= int(r["raw_bytes"]) and size <= 10_000_000):
        raise ValueError("Unexpected byte range")
    if target.exists() and target.stat().st_size == size:
        return target
    tmp = target.with_suffix(".tmp")
    cmd = [
        "curl",
        "--disable",
        "--limit-rate",
        "260000",
        "--retry",
        "2",
        "--retry-delay",
        "3",
        "--retry-all-errors",
        "--connect-timeout",
        "25",
        "--max-time",
        "900",
        "--silent",
        "--show-error",
        "--fail",
        "--max-filesize",
        str(size),
        "--range",
        f"{start}-{stop - 1}",
        "-H",
        f'If-Match: "{r["raw_etag"]}"',
        "-D",
        "-",
        URL + r["raw_key"],
        "-o",
        str(tmp),
    ]
    response = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True)
    text = response.stdout.lower()
    if (
        f"content-range: bytes {start}-{stop - 1}/{r['raw_bytes']}" not in text
        or f'etag: "{r["raw_etag"]}"' not in text
        or " 206 " not in text
        or tmp.stat().st_size != size
    ):
        raise OSError("Unexpected partial response")
    tmp.replace(target)
    return target


def chunks(cache, r, fetch=False):
    total = int(r["raw_bytes"])
    get = download if fetch else filename
    tail = get(cache, r, total - TAIL_BYTES, total)
    yield "summary", tail, None
    for name, (start, stop, cid) in ranges(tail.read_bytes(), total).items():
        yield name, get(cache, r, start, stop), cid


def inventory(cache):
    for r in rows(cache / "index.csv"):
        for name, path, cid in chunks(cache, r):
            _, start, stop = path.stem.rsplit("-", 2)
            yield {
                "clip_id": r["clip_id"],
                "kind": name,
                "start": start,
                "stop_exclusive": stop,
                "raw_etag": r["raw_etag"],
                "sha256": sha(path),
            }


def load_inputs(cache):
    """Verify each selected range before handing it to the decoder."""
    with MANIFEST.open(encoding="utf-8") as f:
        pinned = list(csv.DictReader(f))
    if list(inventory(cache)) != pinned:
        raise OSError("Range digest, ETag or clip selection differs from reference")
    for r in rows(cache / "index.csv"):
        yield (
            r,
            {
                name: (file, cid)
                for name, file, cid in chunks(cache, r)
                if cid is not None
            },
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, required=True)
    args = cli.parse_args()
    cache = args.cache.resolve()
    if cache.is_relative_to(Path(__file__).resolve().parent):
        cli.error("Choose a cache directory outside this kit")
    cache.mkdir(parents=True, exist_ok=True)
    index = cache / "index.csv"
    if not index.exists():
        subprocess.run(
            [
                "curl",
                "--disable",
                "--fail",
                "--silent",
                "--show-error",
                "--limit-rate",
                "1000000",
                "--max-filesize",
                "10000000",
                INDEX,
                "-o",
                str(index),
            ],
            check=True,
        )
    # Four bounded concurrent fetches, up to 1.04 MB/s nominal in aggregate.
    with ThreadPoolExecutor(4) as pool:
        work = [pool.submit(list, chunks(cache, r, fetch=True)) for r in rows(index)]
        for job in work:
            files = job.result()
            print(files[0][1].stem.rsplit("-", 2)[0], flush=True)
    print(f"Verified {len(list(load_inputs(cache)))} recordings")


if __name__ == "__main__":
    main()
