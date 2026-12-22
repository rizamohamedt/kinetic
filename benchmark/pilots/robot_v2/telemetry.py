"""Offline SO-101 response calibration. No device access or actuator writes."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from footage import fetch, groups, video
from projection import Forecaster, resize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import functools
import operator

from metrics import _ssim_gray


def response(actions, delay, gain):
    state = actions[0].astype(float)
    predictions = []
    for t in range(len(actions) - 1):
        target = actions[np.maximum(t - delay, 0), np.arange(6)]
        state = state + gain * (target - state)
        predictions.append(state)
    return np.array(predictions)


def fit(training):
    params = [(delay, gain / 20) for delay in range(7) for gain in range(2, 21)]
    loss = [
        np.mean([np.mean(abs(response(a, d, g) - y), 0) for a, y in training], 0)
        for d, g in params
    ]
    best = np.array(params)[np.argmin(loss, axis=0)]
    return best[:, 0].astype(int), best[:, 1]


def evaluate(job):
    path, episodes = job
    gray = lambda im: cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    rows = []
    cv2.setNumThreads(1)
    with video(path) as read:
        for index, actions in episodes:
            first = read()
            model = Forecaster(first)
            base = gray(resize(first))
            predictions = [gray(model.step(cmd)) for cmd in actions[:-1]]
            s = []
            for pred in predictions:
                target = gray(resize(read()))
                s.append([_ssim_gray(target, base), _ssim_gray(target, pred)])
            rows.append([index, len(predictions), *np.mean(s, axis=0)])
    return rows


def main(cache):
    fetch(cache, False)
    batches = list(groups(cache))
    data = []
    for n, (_, episodes) in enumerate(batches):
        table = pq.read_table(
            cache / f"data/chunk-000/file-{n:03d}.parquet",
            columns=["observation.state", "episode_index"],
        )
        y = np.array(table["observation.state"].to_pylist())
        ids = np.array(table["episode_index"].to_pylist())
        for index, actions in episodes:
            target = y[ids == index]
            assert (
                target.shape == actions.shape
                and np.isfinite(target).all()
                and index == len(data)
            )
            data.append((actions, target[1:]))
    params = fit(data[:6])
    print(params, flush=True)
    with ProcessPoolExecutor(5) as pool:
        rows = functools.reduce(operator.iadd, pool.map(evaluate, batches), [])
    for row, (a, target) in zip(rows, data, strict=True):
        for pred in (a[:-1], response(a, 3, 0.42), response(a, *params)):
            row.append(np.abs(pred - target).mean())
    with Path(__file__).with_name("telemetry.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "episode",
                "frames",
                "repeat_ssim",
                "revised_ssim",
                "command_mae",
                "fixed_lag_mae",
                "fit_lag_mae",
            ]
        )
        w.writerows(rows)
    a = np.array(rows[6:])
    print(
        a[:, 1].sum(), a[:, 2:].mean(0), sum(a[:, 3] > a[:, 2]), sum(a[:, 6] < a[:, 5])
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
