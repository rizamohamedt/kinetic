"""Export an offline NumPy runner and verify every held-out score."""

import csv
import inspect
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

import knot_model
from benchmark import CHANNELS, NORMAL, ROOT
from contact import align, assignments, describe, load
from kernel import events, views, wave
from knot import FAULTS, train
from knot_model import infer, profile
from phase import terminal, timing, turns
from trio import combine


def forest_data(forest):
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

    return {
        "roots": roots,
        "depth": max(t.max_depth for t in trees),
        "left": child("children_left"),
        "right": child("children_right"),
        "feature": np.concatenate([np.maximum(0, t.feature) for t in trees]),
        "threshold": np.concatenate([t.threshold for t in trees]),
        "votes": np.concatenate([t.value[:, 0] for t in trees]),
    }


def branches(x):
    return [
        np.array([f(z) for z in x])
        for f in (timing, describe, lambda z: timing(z) + terminal(z) + turns(z))
    ]


def forest_scores(v, data):
    v = v.astype(np.float32)
    idx = np.broadcast_to(data["roots"], (len(v), len(data["roots"]))).copy()
    left, right, threshold, feature = [
        data[k] for k in ("left", "right", "threshold", "feature")
    ]
    for _ in range(int(data["depth"])):
        test = v[np.arange(len(v))[:, None], feature[idx]] <= threshold[idx]
        idx = np.where(test, left[idx], right[idx])
    return data["votes"][idx].mean(1)


def pack(x, y):
    params = train(np.array([profile(z) for z in x]), y)
    for i, (v, n, f) in enumerate(
        zip(branches(x), [300, 200, 200], [0.3, "sqrt", 0.25])
    ):
        model = RandomForestClassifier(
            n_estimators=n,
            max_features=f,
            n_jobs=4,
            random_state=42,
            class_weight="balanced",
        ).fit(v, y)
        assert list(model.classes_) == [*FAULTS, NORMAL]
        params.update({f"forest{i}_" + k: w for k, w in forest_data(model).items()})
    matrices = []
    for i, v in enumerate(views(x)):
        scale = QuantileTransformer(n_quantiles=100)
        h = scale.fit_transform(v)
        params[f"quantiles{i}"] = scale.quantiles_
        params[f"basis{i}"] = h
        matrices.append(rbf_kernel(h, h, gamma=4 / h.shape[1]))
    matrix = np.mean(matrices, axis=0)
    dual = np.zeros((len(x), 4))
    bias = np.zeros(4)
    for j, label in enumerate([*FAULTS, NORMAL]):
        svm = SVC(C=2, kernel="precomputed", class_weight="balanced").fit(
            matrix, y == label
        )
        dual[svm.support_, j] = svm.dual_coef_[0]
        bias[j] = svm.intercept_[0]
    support = np.any(dual != 0, axis=1)
    for i in range(4):
        params[f"basis{i}"] = params[f"basis{i}"][support]
    return dict(params, dual=dual[support], bias=bias)


def transform(v, q):
    # Mid-rank repeated quantiles, preserving the endpoints of the fitted CDF.
    refs = np.linspace(0, 1, len(q))
    result = np.empty_like(v, dtype=float)
    for j, (values, knots) in enumerate(zip(v.T, q.T)):
        low = np.interp(values, knots, refs)
        high = -np.interp(-values, -knots[::-1], -refs[::-1])
        result[:, j] = np.where(
            values <= knots[0], 0, np.where(values >= knots[-1], 1, (low + high) / 2)
        )
    return result


def combined_scores(x, data):
    forests = []
    for i, v in enumerate(branches(x)):
        prefix = f"forest{i}_"
        forests.append(
            forest_scores(
                v, {k[len(prefix) :]: data[k] for k in data if k.startswith(prefix)}
            )
        )
    phase = (forests[0] + forests[1] + 2 * forests[2]) / 4
    kernels = []
    for i, v in enumerate(views(x)):
        h = transform(v, data[f"quantiles{i}"])
        b = data[f"basis{i}"]
        distance = (h * h).sum(1)[:, None] + (b * b).sum(1) - 2 * h @ b.T
        kernels.append(np.exp((-4 / h.shape[1]) * np.maximum(distance, 0)))
    logits = 2 * (np.mean(kernels, axis=0) @ data["dual"] + data["bias"])
    votes = np.exp(logits - logits.max(1, keepdims=True))
    kernel = np.round(0.75 * phase + 0.25 * votes / votes.sum(1, keepdims=True), 10)
    return combine(*infer(np.array([profile(z) for z in x]), data), kernel, phase)


def predict(x, folder):
    cfg = json.loads((folder / "config.json").read_text())
    if (
        x.ndim != 3
        or x.shape[1:] != (1000, len(cfg["channels"]))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected finite aligned windows of shape (N,1000,14)")
    with np.load(folder / "model.npz", allow_pickle=False) as data:
        p, margins = combined_scores(x, data)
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
    params = pack(x, y)
    cuts = json.loads((ROOT / "trio.json").read_text())["cutoffs"]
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
    source += "".join(
        "\n\n" + inspect.getsource(f)
        for f in [
            align,
            describe,
            timing,
            terminal,
            turns,
            wave,
            events,
            views,
            branches,
            forest_scores,
            transform,
            combine,
            combined_scores,
            predict,
            demo,
        ]
    )
    (dest / "run.py").write_text(source + '\nif __name__=="__main__":\n    demo()\n')
    with (ROOT / "trio.csv").open() as f:
        results = list(csv.DictReader(f))
    labels, p = predict(np.array([windows[int(r["episode"])] for r in results]), dest)
    assert list(labels) == [r["prediction"] for r in results]
    np.testing.assert_array_equal(
        p, [[float(r[k]) for k in config["classes"]] for r in results]
    )
    print("Matched every held-out score and label")


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
