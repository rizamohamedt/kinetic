"""Run the paired simulation benchmark. Alibi is optional for normal use."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .panda import GRID, NAMES, SCALE, Panda


def trial(i):
    from alibi_robotics.engine import Trace, compare

    seed = 750001 + i
    sim = Panda(seed)
    verify = Panda(seed + 10000)
    grid = sim.grid()
    cases = {**GRID, "clean": None, "off grid": ("J1", 5)}
    rng = np.random.default_rng(seed)
    rows = []
    for name, fault in cases.items():
        raw, ok = sim.run(fault)
        obs = raw + rng.normal(size=raw.shape) * SCALE * 0.2
        result = sim.inspect(obs, grid)

        def branches(_):
            return 0, ((k, k, v) for k, v in grid.items())

        other, _ = compare(
            Trace(sim.t, sim.ref, obs, "Kinetic"), sim.ref, SCALE, NAMES, branches
        )
        label = (
            other["branches"][0]["label"] if other["status"] == "compatible" else None
        )
        winner = result["winner"]
        before = after = repaired = None
        if winner:
            _, repaired = sim.run(fault, GRID[winner])
            _, before = verify.run(fault)
            _, after = verify.run(fault, GRID[winner])
        rows.append(
            {
                "seed": seed,
                "verify_seed": seed + 10000,
                "case": name,
                "nominal": sim.ok,
                "original": ok,
                "onset": result["start"],
                "status": result["status"],
                "kinetic": winner,
                "alibi_onset": other["index"],
                "alibi_status": other["status"],
                "alibi": label,
                "repaired": repaired,
                "verify_nominal": verify.ok,
                "verify_before": before,
                "verify_after": after,
            }
        )
    return rows


if __name__ == "__main__":
    from importlib.metadata import version

    if version("alibi-robotics") != "0.3.1":
        raise RuntimeError("Use alibi-robotics 0.3.1")
    with ProcessPoolExecutor(6) as pool:
        data = [r for batch in pool.map(trial, range(12)) for r in batch]
    with Path(sys.argv[1]).open("x") as file:
        w = csv.DictWriter(file, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
