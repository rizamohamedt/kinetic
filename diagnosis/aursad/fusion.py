"""Fixed Phase, Transfer and external torque dictionary ensemble."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, load
from kernel import kernel_votes
from phase import FAULTS, candidates, forest_votes
from transfer import combine, decide, inputs, ridge, source_filters


def ridge_votes(train, y, test, filters, weights):
    x = inputs(train, filters)
    validation = np.zeros((len(y), 4))
    for a, b in StratifiedKFold(5).split(x[0], y):
        validation[b] = ridge(
            [v[a] for v in x], y[a], [v[b] for v in x], weights=weights
        )
    return validation, ridge(x, y, inputs(test, filters), weights=weights)


def fuse(phase, kernel, local, external):
    rank, checks = combine(kernel, local)
    votes = 0.5 * phase + 0.25 * rank + 0.25 * external
    # Use event scores for damage and extra parts, dictionary votes for missing screws.
    joint = 0.1 * phase + 0.2 * external
    evidence = np.column_stack(
        [
            joint[:, 0] - 0.5 * joint[:, 3] + 0.7 * checks[:, 0],
            joint[:, 1] + 0.7 * checks[:, 1],
            0.1 * phase[:, 2] + 0.1 * checks[:, 2] + 0.8 * external[:, 2],
        ]
    )
    return np.round(votes, 9), np.round(evidence, 9)


def fit(train, y, test, filters):
    forests = forest_votes(train, y, test)
    kernel = kernel_votes(train, y, test, forests=forests)
    local = ridge_votes(train, y, test, filters, (2, 2, 1, 1, 1, 1, 1, 1))
    dictionary = np.loadtxt(Path(__file__).parent / "filters.csv", delimiter=",")
    external = ridge_votes(train, y, test, [dictionary], (3, 3, 1, 1, 1))
    validation, held = [fuse(*parts) for parts in zip(forests, kernel, local, external)]
    rank, signals = validation
    winner = candidates(rank)
    cuts = []
    for j, n in enumerate([67, 55, 141]):
        values = signals[(winner == j) & (y == FAULTS[j]), j]
        if len(values) < n:
            raise ValueError("Training constraint not met")
        cuts.append(float(np.sort(values)[-n]))
    return cuts, decide(*validation, cuts), held


def run(folder):
    filters = source_filters(folder)
    rows = assignments()
    windows = load(folder, rows)
    train = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train])
    cuts, validation, (r, s) = fit(
        [windows[k] for k in train], y, [windows[k] for k in test], filters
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
    (ROOT / "fusion.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "fusion.csv").open("w") as f:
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
