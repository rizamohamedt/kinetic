"""Run paired cloth folds and save the first pair of mesh trajectories."""

import argparse
import csv
import statistics
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def run(dest, workers):
    dest.mkdir(exist_ok=False, parents=True)
    exe = (dest / "fold").resolve()
    subprocess.run(
        [
            "c++",
            "-O3",
            "-std=c++17",
            str(Path(__file__).with_name("fold.cpp")),
            "-o",
            exe,
        ],
        check=True,
    )

    def trial(job):
        j, travel = job
        # Paired grid, starting with nominal friction and bend settings.
        mu = [0.55, 0.25, 0.4, 0.7, 0.85][j % 5]
        bend = [0.0002, 0.00006, 0.0001, 0.0006, 0.002][(j // 5) % 5]
        lift = [0.155, 0.12][j // 25]
        sim = subprocess.run(
            [str(exe), str(travel), str(lift), str(bend), str(mu), str(int(j == 0))],
            capture_output=True,
            check=True,
        )
        if not j:
            (dest / ("full.txt" if travel > 0.9 else "short.txt")).write_bytes(
                sim.stdout
            )
        rms, worst, peak, speed, surface = map(float, sim.stderr.split())
        return [
            j,
            travel,
            lift,
            bend,
            mu,
            rms,
            worst,
            peak,
            speed,
            surface,
            int(rms <= 0.045 and surface <= 0.045 and speed < 0.05),
        ]

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(trial, ((j, t) for j in range(50) for t in (0.8, 0.98))))
    exe.unlink()
    with (dest / "folds.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "case",
                "travel_ratio",
                "lift_m",
                "bend",
                "friction",
                "hem_rms_m",
                "worst_hem_m",
                "peak_extension",
                "final_speed_m_s",
                "surface_rms_m",
                "pass",
            ]
        )
        w.writerows(rows)
    for group in [rows[::2], rows[1::2]]:
        print(
            group[0][1],
            sum(r[-1] for r in group),
            statistics.median(r[5] for r in group),
            max(r[7] for r in group),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    run(args.output, args.workers)
