"""Two neural branches with piecewise linear inputs for AURSAD."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch as t
from sklearn.model_selection import StratifiedKFold
from torch import nn

from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, load
from knot_model import expand, infer, profile
from phase import FAULTS
from temporal import calibrate
from transfer import decide


def network(x, y, seed, epochs):
    t.manual_seed(seed)
    knots = np.quantile(
        x, [0, 0.015, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.985, 1], axis=0
    )
    a = t.tensor(expand(x, knots) - 0.5)

    labels = t.tensor(y)
    net = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(a.size(1), 64),
        nn.Tanh(),
        nn.Dropout(0.25),
        nn.Linear(64, 4),
    )
    opt = t.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.03)
    loss = nn.CrossEntropyLoss(weight=(len(y) / t.bincount(labels).float()).sqrt())

    for epoch in range(epochs):
        net.train()
        for ix in t.randperm(len(y)).split(128):
            opt.zero_grad()
            err = loss(net(a[ix]), labels[ix])
            err.backward()
            opt.step()

    return knots, [p.detach().numpy().T.copy() for p in net.parameters()]


def train(x, y):
    t.set_num_threads(2)
    indices = np.searchsorted([*FAULTS, NORMAL], y)
    params = {}
    # Damage uses relative timings and peak loads. Parts use local signal statistics.
    for i, (index, epochs) in enumerate(
        [(np.arange(4, 50), 10), (np.r_[0:14, 50:110], 36)]
    ):
        params[f"index{i}"] = index
        models = [network(x[:, index], indices, seed, epochs) for seed in range(3)]
        params[f"knots{i}"] = models[0][0]
        for key, values in zip(("w", "b", "v", "c"), zip(*(m[1] for m in models))):
            array = np.stack(values).astype(float)
            params[f"{key}{i}"] = array[:, None, :] if array.ndim == 2 else array
    return params


def fit(x, y):
    votes = np.zeros((len(y), 4))
    checks = np.zeros((len(y), 3))
    for a, b in StratifiedKFold(5).split(x, y):
        votes[b], checks[b] = infer(x[b], train(x[a], y[a]))
    cuts = calibrate(votes, checks, y)
    return train(x, y), cuts, decide(votes, checks, cuts)


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train_ids = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train_ids])
    model, cuts, validation = fit(np.array([profile(windows[k]) for k in train_ids]), y)
    r, s = infer(np.array([profile(windows[k]) for k in test]), model)
    labels = decide(r, s, cuts)
    truth = np.array([rows[k][1] for k in test])
    report = {
        "labels": LABELS,
        "cutoffs": dict(zip(FAULTS, cuts)),
        "validation": score(y, validation),
        "test": score(truth, labels),
    }
    print(report)
    (ROOT / "knot.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "knot.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "episode",
                "truth",
                "prediction",
                *FAULTS,
                NORMAL,
                *["check_" + k for k in FAULTS],
            ]
        )
        w.writerows(
            (k, l, g, *v, *q) for k, l, g, v, q in zip(test, truth, labels, r, s)
        )

    return model, cuts


if __name__ == "__main__":
    run(Path(sys.argv[1]))
