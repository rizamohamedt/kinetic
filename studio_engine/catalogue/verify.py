"""Run both directions for every generated mechanism."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj

from .assets import CATALOGUE, resolve, scene


def trial(key):
    values = []
    for verb in ("open", "close"):
        model = mj.MjModel.from_xml_string(scene(*resolve(f"{verb} {key}")))
        data = mj.MjData(model)
        mj.mj_resetDataKeyframe(model, data, 0)
        mj.mj_step(model, data, nstep=1500)
        assert abs(data.time - 3) < 1e-6
        values.extend(
            [
                abs(data.qpos[0] - data.ctrl[0]) / model.jnt_range[0, 1],
                abs(data.qvel[0]),
            ]
        )
    return [key, *values, int(max(values[::2]) < 0.05 and max(values[1::2]) < 0.01)]


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        rows = list(pool.map(trial, CATALOGUE, chunksize=25))
    with Path(__file__).with_name("checks.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["id", "open_error", "open_speed", "close_error", "close_speed", "pass"]
        )
        writer.writerows(rows)
    print(len(rows), sum(row[-1] for row in rows))
