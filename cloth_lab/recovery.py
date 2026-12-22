"""Evaluate a midpoint correction on a separate grid of simulated folds."""

import csv
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def run(exe, case):
    travel, lift, bend, friction = case
    row = list(case)
    for feedback in (0, 1):
        args = [exe, travel, lift, bend, friction, 0, feedback]
        sim = subprocess.run(list(map(str, args)), capture_output=True, check=True)
        hem, _, peak, speed, surface = map(float, sim.stderr.split())
        row.extend(
            [
                hem,
                surface,
                speed,
                peak,
                int(max(hem, surface) <= 0.045 and speed < 0.05),
            ]
        )
    return row


def main():
    cases = product(
        [0.76, 0.83, 0.90, 0.97], [0.13, 0.145], [0.00015, 0.0004], [0.325, 0.625]
    )
    with tempfile.TemporaryDirectory() as folder:
        exe = Path(folder) / "fold"
        subprocess.run(
            ["c++", "-O3", "-std=c++17", ROOT / "fold.cpp", "-o", exe], check=True
        )
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda c: run(exe, c), cases))
    with (ROOT / "recovery.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["travel", "lift_m", "bend", "friction"]
            + [
                mode + "_" + key
                for mode in ["fixed", "feedback"]
                for key in ["hem_m", "surface_m", "speed_m_s", "peak_extension", "pass"]
            ]
        )
        writer.writerows(rows)
    for offset in (4, 9):
        print(
            sum(r[offset + 4] for r in rows),
            median(r[offset] for r in rows),
            max(r[offset + 3] for r in rows),
        )
    print(
        "rescued",
        sum(r[13] > r[8] for r in rows),
        "lost",
        sum(r[13] < r[8] for r in rows),
    )


if __name__ == "__main__":
    main()
