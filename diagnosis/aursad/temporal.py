"""Calibrate normal-cycle forecast errors on the training split only."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, load
from phase import FAULTS, candidates, terminal, turns
from seating import timing
from temporal_model import learn, residuals
from transfer import decide


def calibrate(p, checks, y, budget=9):
    # Maximize out-of-fold correct diagnoses under the normal-cycle budget.
    winner = candidates(p)
    states = {0: (0, [])}
    for j, name in enumerate(FAULTS):
        new = {}
        for cut in np.unique(np.r_[checks[winner == j, j], 2.0]):
            mask = (winner == j) & (checks[:, j] >= cut)
            fp = int(np.sum(mask & (y == NORMAL)))
            hit = int(np.sum(mask & (y == name)))
            for n, (count, cuts) in states.items():
                candidate = (count + hit, cuts + [float(cut)])
                if n + fp <= budget and candidate > new.get(n + fp, (-1, [])):
                    new[n + fp] = candidate
        states = new
    return max((count, -n, cuts) for n, (count, cuts) in states.items())[2]


def matrix(x, params):
    base = np.array([timing(z) + turns(z) + terminal(z) for z in x])
    return np.column_stack((base, residuals(x, params)))


def train(x, y):
    params = learn(x[y == NORMAL])
    v = matrix(x, params)
    rank = RandomForestClassifier(
        n_estimators=180, n_jobs=4, class_weight="balanced", random_state=42
    ).fit(v, y)
    assert list(rank.classes_) == [*FAULTS, NORMAL]
    return params, rank


def estimates(model, x):
    params, rank = model
    v = matrix(x, params)
    p = np.round(rank.predict_proba(v), 9)
    return p, p[:, :3]


def fit(x, y):
    votes = np.zeros((len(y), 4))
    checks = np.zeros((len(y), 3))
    for a, b in StratifiedKFold(5).split(x, y):
        votes[b], checks[b] = estimates(train(x[a], y[a]), x[b])
    cuts = calibrate(votes, checks, y)
    return train(x, y), cuts, decide(votes, checks, cuts)


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train_ids = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train_ids])
    model, cuts, validation = fit(np.array([windows[k] for k in train_ids]), y)
    r, s = estimates(model, np.array([windows[k] for k in test]))
    labels = decide(r, s, cuts)
    truth = np.array([rows[k][1] for k in test])
    report = {
        "labels": LABELS,
        "cutoffs": dict(zip(FAULTS, cuts)),
        "validation": score(y, validation),
        "test": score(truth, labels),
    }
    print(report)
    (ROOT / "temporal.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "temporal.csv").open("w") as f:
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
