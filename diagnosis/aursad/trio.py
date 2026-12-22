"""Combine Knot, Kernel and Phase using out-of-fold calibration."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

import knot
from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, load
from kernel import kernel_votes
from knot_model import infer, profile
from phase import FAULTS, forest_votes
from temporal import calibrate
from transfer import decide


def combine(neural, margins, kernel, phase):
    # Kernel already contains 75% Phase. Recover the independent SVM vote.
    svm = 4 * kernel - 3 * phase
    rank = 0.2 * neural + 0.5 * kernel + 0.3 * phase
    damage = margins[:, 0] + 0.25 * (
        (kernel[:, 0] - kernel[:, 3]) + (phase[:, 0] - phase[:, 3])
    )
    extra = 0.8 / (1 + np.exp(-margins[:, 1])) + 0.2 * (svm[:, 1] - svm[:, 3])
    missing = 0.8 * neural[:, 2] + 0.2 * (phase[:, 2] - phase[:, 3])
    return np.round(rank, 8), np.round(np.column_stack((damage, extra, missing)), 7)


def fit(x, y, target):
    features = np.array([profile(z) for z in x])
    votes = np.zeros((len(y), 4))
    margins = np.zeros((len(y), 3))
    for a, b in StratifiedKFold(5).split(features, y):
        votes[b], margins[b] = infer(features[b], knot.train(features[a], y[a]))
    forests = forest_votes(x, y, target)
    kernels = kernel_votes(x, y, target, forests=forests)
    r, s = combine(votes, margins, kernels[0], forests[0])
    cuts = calibrate(r, s, y, budget=9)
    held = infer(np.array([profile(z) for z in target]), knot.train(features, y))
    return cuts, decide(r, s, cuts), combine(*held, kernels[1], forests[1])


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train_ids = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train_ids])
    cuts, validation, (r, s) = fit(
        [windows[k] for k in train_ids], y, [windows[k] for k in test]
    )
    labels = decide(r, s, cuts)
    truth = np.array([rows[k][1] for k in test])
    report = {
        "labels": LABELS,
        "cutoffs": dict(zip(FAULTS, cuts)),
        "validation": score(y, validation),
        "test": score(truth, labels),
    }
    print(report)
    (ROOT / "trio.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "trio.csv").open("w") as f:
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


if __name__ == "__main__":
    run(Path(sys.argv[1]))
