"""Time complete 81-frame CPU rollouts from already loaded first views and paths."""

import argparse, csv
import concurrent.futures
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

# Avoid nested parallel BLAS inside the per-clip SVD.
for key in [
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
]:
    os.environ[key] = "1"
import cv2
import numpy as np
import advanced, rapid, methods, download, timing_pair

cv2.setNumThreads(1)


def inputs(folder):
    syn, real, _ = download.files()
    items = []
    for row in syn + real:
        p = folder / (Path(row[0]).stem + ".npz")
        with np.load(p, allow_pickle=False) as data:
            items.append(
                (p.stem, (data["first"].copy(), data["cam"].copy(), data["K"].copy()))
            )
    return items


def time_predictor(fn, items, n, repeat):
    def run(item):
        label, args = item
        frames = fn(*args)
        if (
            frames.shape != (81, 128, 128, 3)
            or frames.dtype != np.uint8
            or not frames.flags.c_contiguous
        ):
            raise ValueError(label)
        # The function returns a new materialized contiguous array on the CPU.
        return int(frames[-1, 61, 63, 0])

    throughputs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as pool:

        def one():
            if n == 1:
                return sum(map(run, items))
            return sum(pool.map(run, items))

        warmup = one()
        for _ in range(repeat):
            start = time.perf_counter_ns()
            check = one()
            elapsed = (time.perf_counter_ns() - start) * 1e-9
            assert check == warmup
            throughputs.append(len(items) * 81 / elapsed)
    med = statistics.median(throughputs)
    return dict(
        cpu_workers=n,
        clips=len(items),
        frames=len(items) * 81,
        median_fps=med,
        median_future_fps=med * 80 / 81,
        equivalent_us_per_output=1e6 / med,
        throughput_ratio_to_15fps=med / 15.0,
        passes_fps=throughputs,
        check_sum=warmup,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=Path("output/inputs"))
    p.add_argument("--out", type=Path, default=Path("output/speed.json"))
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument(
        "--receipts",
        type=Path,
        help="Optional matching sprint_sha256.csv from a prior run",
    )
    opts = p.parse_args()
    items = inputs(opts.inputs)
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    doc = dict(
        cpu=cpu,
        system=platform.platform(),
        python=platform.python_version(),
        numpy=np.__version__,
        opencv=cv2.__version__,
        logical_cpus=os.cpu_count(),
        compiler=subprocess.check_output(["c++", "--version"], text=True).splitlines()[
            0
        ],
        binaries={
            p.name: p.stat().st_size
            for p in Path(__file__).resolve().parent.glob("lib*.so")
        },
        timings={},
    )
    for label, fn in (
        ("rapid", rapid.predict),
        ("rapid_calibrated", advanced.fast),
        ("sprint", methods.sprint),
    ):
        runs = []
        for workers in (1, 6):
            gc.collect()
            stats = time_predictor(fn, items, workers, opts.repeat)
            print(
                label,
                workers,
                stats["median_fps"],
                stats["throughput_ratio_to_15fps"],
                flush=True,
            )
            runs.append(stats)
        doc["timings"][label] = runs
    opts.out.parent.mkdir(exist_ok=True, parents=True)
    receipts = None
    if opts.receipts:
        with opts.receipts.open() as file:
            receipts = {r["clip"]: r["sprint_sha256"] for r in csv.DictReader(file)}
    nested, rows = timing_pair.check_and_time(
        items, methods.sprint, opts.repeat, receipts
    )
    assert nested["check_sum"] == doc["timings"]["sprint"][0]["check_sum"]
    doc["one_clip"] = nested
    print("sprint, six workers inside each clip", nested["median_fps"], flush=True)
    with (opts.out.parent / "sprint_sha256.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    opts.out.write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
