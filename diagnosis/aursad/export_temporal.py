"""Export an offline NumPy runner and verify every held-out vote."""

import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np

import temporal_model
from benchmark import CHANNELS, NORMAL, ROOT
from contact import align, assignments, load
from temporal import FAULTS, matrix, terminal, timing, train, turns


def predict(x, folder):
    cfg = json.loads((folder / "config.json").read_text())
    if (
        x.ndim != 3
        or x.shape[1:] != (1000, len(cfg["channels"]))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite aligned windows of shape (N,1000,14)")
    with np.load(folder / "model.npz", allow_pickle=False) as data:
        v = matrix(x, [data[k] for k in ("mu", "scale", "weights")]).astype(np.float32)
        idx = np.broadcast_to(data["roots"], (len(x), len(data["roots"]))).copy()
        left, right, threshold, feature = [
            data[k] for k in ("left", "right", "threshold", "feature")
        ]
        for _ in range(int(data["depth"])):
            test = v[np.arange(len(x))[:, None], feature[idx]] <= threshold[idx]
            idx = np.where(test, left[idx], right[idx])
        p = np.round(data["votes"][idx].mean(1), 9)
    j = (p[:, :3] * cfg["multipliers"]).argmax(1)
    accepted = p[np.arange(len(j)), j] >= np.array(cfg["cutoffs"])[j]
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
        print(name, " | forest votes", v.round(3))


def export(folder, dest):
    dest.mkdir(exist_ok=True, parents=True)
    rows = assignments()
    windows = load(folder, rows)
    ids = [k for k in windows if rows[k][0] == "train"]
    y = np.array([rows[k][1] for k in ids])
    x = np.array([windows[k] for k in ids])
    (mu, scale, w), forest = train(x, y)
    cuts = json.loads((ROOT / "temporal.json").read_text())["cutoffs"]
    config = {
        "channels": CHANNELS,
        "classes": [*FAULTS, NORMAL],
        "sample_rate_hz": 100,
        "multipliers": [1.25, 1.5, 1.5],
        "cutoffs": [cuts[k] for k in FAULTS],
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    trees = [e.tree_ for e in forest.estimators_]
    roots = np.cumsum([0] + [t.node_count for t in trees[:-1]])

    def child(key):
        # Keep a leaf at itself as deeper branches continue.
        return np.concatenate(
            [
                i
                + np.where(
                    t.children_left < 0, np.arange(t.node_count), getattr(t, key)
                )
                for t, i in zip(trees, roots)
            ]
        )

    np.savez_compressed(
        dest / "model.npz",
        mu=mu,
        scale=scale,
        weights=w,
        roots=roots,
        depth=max(t.max_depth for t in trees),
        left=child("children_left"),
        right=child("children_right"),
        feature=np.concatenate([np.maximum(0, t.feature) for t in trees]),
        threshold=np.concatenate([t.threshold for t in trees]),
        votes=np.concatenate([t.value[:, 0] for t in trees]),
    )
    np.save(
        dest / "example.npy",
        x[[np.flatnonzero(y == label)[0] for label in config["classes"]]],
    )
    source = "import json, sys\nfrom pathlib import Path\n" + inspect.getsource(
        temporal_model
    )
    source += "".join(
        "\n\n" + inspect.getsource(f)
        for f in [align, timing, turns, terminal, matrix, predict, demo]
    )
    (dest / "run.py").write_text(source + '\nif __name__=="__main__":\n    demo()\n')
    with (ROOT / "temporal.csv").open() as f:
        results = list(csv.DictReader(f))
    labels, p = predict(np.array([windows[int(r["episode"])] for r in results]), dest)
    assert list(labels) == [r["prediction"] for r in results]
    np.testing.assert_array_equal(
        p, [[float(r[k]) for k in config["classes"]] for r in results]
    )
    print("Matched every held-out vote and label")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
