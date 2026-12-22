"""Repeat the original signals and test off-grid response times on fresh waveforms."""

import csv
import sys
from pathlib import Path

import numpy as np

from .tracking import tracking


def compare(seed, case, t, x, y, truth=None):
    from alibi_robotics.engine import Trace
    from alibi_robotics.engine import tracking as alibi

    k, _ = tracking(t, x, y, 0.01)
    a, _ = alibi(Trace(t, x, y, "synthetic"), [0.01] * x.shape[1])

    def family(label):
        return label.split()[0] if label else None

    def other(row):
        return {"Time shift": "delay", "First order": "lag"}[row["family"]]

    first = a["branches"][0] if a["branches"] else None
    selected = k["winner"] or k["preferred"]
    return {
        "seed": seed,
        "case": case,
        "true_ms": truth,
        "kinetic_gate": k["status"],
        "kinetic_choice": family(selected),
        "screened": family(k["screened"]),
        "kinetic_grid": selected,
        "kinetic_rank1": family(k["branches"][0]["name"]) if k["branches"] else None,
        "kinetic_ms": 1000 * k["lag_seconds"] if k["lag_seconds"] is not None else None,
        "alibi_gate": a["status"],
        "alibi_rank1": other(first) if first else None,
        "alibi_choice": other(first) if a["status"] == "compatible" else None,
        "alibi_grid": first["label"] if first else None,
    }


def rows():
    from .signals import waveforms

    for seed, case, t, x, y in waveforms():
        yield compare(seed, case, t, x, y, 40 if case == "lag" else None)
    for seed in range(46500, 46700):
        rng = np.random.default_rng(seed)
        t = np.arange(240) / 100
        x = np.sin(
            t[:, None] * rng.uniform(3, 10, 2) + rng.uniform(-2, 2, 2)
        ) + 0.25 * np.cos(t[:, None] * rng.uniform(11, 22, 2))
        tau = rng.uniform(0.022, 0.074)
        y = x.copy()
        for j in range(1, len(t)):
            y[j] = y[j - 1] + (1 - np.exp(-0.01 / tau)) * (x[j - 1] - y[j - 1])
        noise = rng.normal(0, 0.003, x.shape)
        prefix = "fresh_" if seed < 46600 else "confirm_"
        yield compare(seed, prefix + "lag", t, x, y + noise, tau * 1000)
        yield compare(
            seed,
            prefix + "delay",
            t,
            x,
            x[np.maximum(0, np.arange(len(t)) - rng.integers(2, 14))] + noise,
        )
        yield compare(seed, prefix + "clean", t, x, x + noise)


if __name__ == "__main__":
    from importlib.metadata import version

    if version("alibi-robotics") != "0.3.1":
        raise RuntimeError("Use alibi-robotics 0.3.1")
    data = list(rows())
    with Path(sys.argv[1]).open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)
