"""Export an offline NumPy runner and verify every held-out score."""

import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np

import knot_model
from benchmark import CHANNELS, NORMAL, ROOT
from contact import align, assignments, load
from knot import FAULTS, train
from knot_model import infer, profile


def predict(x, folder):
    cfg = json.loads((folder / "config.json").read_text())
    if (
        x.ndim != 3
        or x.shape[1:] != (1000, len(cfg["channels"]))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite aligned windows of shape (N,1000,14)")
    with np.load(folder / "model.npz", allow_pickle=False) as data:
        p, margins = infer(np.array([profile(z) for z in x]), data)
    j = (p[:, :3] * cfg["multipliers"]).argmax(1)
    accepted = margins[np.arange(len(j)), j] >= np.array(cfg["cutoffs"])[j]
    return np.array(cfg["classes"])[np.where(accepted, j, 3)], p


def demo():
    folder = Path(__file__).resolve().parent
    if len(sys.argv) > 1:
        raw = np.load(sys.argv[1], allow_pickle=False)
        if (
            raw.ndim != 2
            or raw.shape[1] != 14
            or not len(raw)
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Supply a finite T by 14 NumPy array at 100 Hz")
        x = align(raw)[None]
    else:
        x = np.load(folder / "example.npy", allow_pickle=False)
    labels, p = predict(x, folder)
    for name, v in zip(labels, p):
        print(name, " | model scores", v.round(3))


def export(folder, dest):
    dest.mkdir(exist_ok=True, parents=True)
    rows = assignments()
    windows = load(folder, rows)
    ids = [k for k in windows if rows[k][0] == "train"]
    y = np.array([rows[k][1] for k in ids])
    x = np.array([windows[k] for k in ids])
    params = train(np.array([profile(z) for z in x]), y)
    cuts = json.loads((ROOT / "knot.json").read_text())["cutoffs"]
    config = {
        "channels": CHANNELS,
        "classes": [*FAULTS, NORMAL],
        "sample_rate_hz": 100,
        "multipliers": [1.25, 1.5, 1.5],
        "cutoffs": [cuts[k] for k in FAULTS],
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    np.savez_compressed(dest / "model.npz", **params)
    np.save(
        dest / "example.npy",
        x[[np.flatnonzero(y == label)[0] for label in config["classes"]]],
    )
    source = "import json\nimport sys\nfrom pathlib import Path\n" + inspect.getsource(
        knot_model
    )
    source += "".join("\n\n" + inspect.getsource(f) for f in [align, predict, demo])
    (dest / "run.py").write_text(source + '\nif __name__=="__main__":\n    demo()\n')
    with (ROOT / "knot.csv").open() as f:
        results = list(csv.DictReader(f))
    labels, p = predict(np.array([windows[int(r["episode"])] for r in results]), dest)
    assert list(labels) == [r["prediction"] for r in results]
    np.testing.assert_array_equal(
        p, [[float(r[k]) for k in config["classes"]] for r in results]
    )
    print("Matched every held-out score and label")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
