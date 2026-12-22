"""Combine four signal kernels with the frozen Phase forest architecture."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC

from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, load
from phase import FAULTS, candidates, forest_votes, terminal
from seating import timing


def wave(z):
    v = z[:, 1]
    f = z[:, 4]
    start = np.argmax(np.convolve(f, np.ones(7) / 7, mode="same") > 12)
    peak = v.argmax()
    r = []
    for a, b in [
        (start + 40, start + 340),
        (start + 60, peak - 25),
        (start - 20, start + 120),
        (peak - 160, peak - 10),
    ]:
        w = z[np.clip(np.arange(a, max(a + 70, b)), 0, len(z) - 1)]
        u = w[:, [1, 4, 7]]
        av = u.mean(0)
        s = u.std(0)
        spectrum = np.fft.rfft((u - av) * np.hanning(len(u))[:, None], n=1024, axis=0)
        p = abs(spectrum)
        lg = p[48:69].argmax(0) + 48
        r.extend(lg)
        r.extend(av)
        r.extend(s)
        r.extend(p[lg, np.arange(3)] / (p[3:].sum(0) + 1e-7))
        phase = np.angle(spectrum[59])
        r.extend(np.cos(phase[0] - phase[1:]))
        r.extend(np.sin(phase[0] - phase[1:]))
        # Subtract the previous period.
        d = u[17:] - u[:-17]
        r.extend(d.std(0))
        r.extend(np.max(abs(d), axis=0))
        r.extend(np.max(u, axis=0) - av)
        r.extend(np.percentile(u, 90, axis=0) - av)
    return r


def events(z):
    v = z[:, 1]
    f = z[:, 4]
    load = np.convolve(f, np.ones(7) / 7, "same")
    active = np.flatnonzero(load > 12)
    on = active[0] if active.size else 0
    off = active[-1] if active.size else 0
    peak = v.argmax()
    q = []
    for a in [on, peak, off]:
        ix = np.clip(np.arange(a - 100, a + 100), 0, len(v) - 1)
        u = z[ix][:, [1, 4, 7]].reshape(20, 10, 3)
        q.extend(u.mean(1).ravel())
        q.extend(u.std(1).ravel())
    return q


def views(windows):
    stats = np.stack([timing(z) for z in windows])
    intervals = np.stack([z[:800][:, [1, 4, 7]] for z in windows]).reshape(
        len(windows), 40, 20, 3
    )
    binned = np.column_stack(
        [
            stats[:, :12],
            intervals.mean(2).reshape(len(windows), -1),
            intervals.std(2).reshape(len(windows), -1),
        ]
    )
    spectral = np.column_stack(
        [stats, np.stack([wave(z) + terminal(z) for z in windows])]
    )
    return stats, binned, spectral, np.stack([events(z) for z in windows])


def support(train, y, target):
    # A separate empirical CDF for each training fold and feature.
    kernels = []
    for x, v in zip(train, target):
        scale = QuantileTransformer(n_quantiles=100)
        t = scale.fit_transform(x)
        gamma = 4 / x.shape[1]
        kernels.append(
            np.vstack(
                [
                    rbf_kernel(t, t, gamma=gamma),
                    rbf_kernel(scale.transform(v), t, gamma=gamma),
                ]
            )
        )
    k = np.mean(kernels, axis=0)
    result = []
    for label in [*FAULTS, NORMAL]:
        model = SVC(C=2, kernel="precomputed", class_weight="balanced")
        model.fit(k[: len(y)], y == label)
        result.append(model.decision_function(k[len(y) :]))
    return softmax(2 * np.column_stack(result), axis=1)


def evidence(p):
    # An absolute extra-part vote floor prevents low support for normal
    # from being sufficient when fault classes disagree.
    signal = p[:, :3] - p[:, 3:]
    signal[:, 1] = p[:, 1]
    return signal


def calibrate(p, y):
    winner = candidates(p)
    signals = evidence(p)
    cuts = []
    for i, n in enumerate([66, 51, 141]):
        values = signals[(y == FAULTS[i]) & (winner == i), i]
        if len(values) < n:
            raise ValueError("Insufficient validation hits")
        cuts.append(float(np.sort(values)[-n]))
    return cuts


def decide(p, cuts):
    j = candidates(p)
    return np.where(
        evidence(p)[np.arange(len(p)), j] >= np.array(cuts)[j],
        np.array(FAULTS)[j],
        NORMAL,
    )


def kernel_votes(train, y, test, *, forests=None):
    a = views(train)
    valid = np.zeros((len(y), 4))
    for u, v in StratifiedKFold(5).split(a[0], y):
        valid[v] = support([x[u] for x in a], y[u], [x[v] for x in a])
    old_valid, old_test = forest_votes(train, y, test) if forests is None else forests
    mixed = np.round(0.75 * old_valid + 0.25 * valid, 10)
    p = np.round(0.75 * old_test + 0.25 * support(a, y, views(test)), 10)
    return mixed, p


def fit(train, y, test):
    mixed, p = kernel_votes(train, y, test)
    cuts = calibrate(mixed, y)
    return cuts, decide(mixed, cuts), p


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train])
    cuts, validation, p = fit(
        [windows[k] for k in train], y, [windows[k] for k in test]
    )
    labels = decide(p, cuts)
    truth = np.array([rows[k][1] for k in test])
    report = {
        "labels": LABELS,
        "cutoffs": dict(zip(FAULTS, cuts)),
        "validation": score(y, validation),
        "test": score(truth, labels),
    }
    print(report)
    (ROOT / "kernel.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "kernel.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["episode", "truth", "prediction", *FAULTS, NORMAL])
        w.writerows((k, l, g, *v) for k, l, g, v in zip(test, truth, labels, p))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
