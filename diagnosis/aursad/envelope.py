"""Use local changes in force and torque to verify a proposed fault."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.special import softmax
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, load
from kernel import support, views
from phase import FAULTS, candidates, forest_votes
from seating import timing


def orbit(z):
    v = z[:, 1]
    f = z[:, 4]
    active = np.flatnonzero(uniform_filter1d(f, 7) > 12)
    start = active[0] if active.size else 0
    release = active[-1] if active.size else 0
    peak = v.argmax()
    w = z[:, 1:8] / np.array([0.025, 2, 2, 2, 0.25, 0.25, 0.1])
    carrier = np.exp(-2j * np.pi * 0.0575 * np.arange(len(v)))
    raw = (w - uniform_filter1d(w, 19, axis=0)) * carrier[:, None]
    results = []
    for size in (19, 35):
        s = uniform_filter1d(raw, size, axis=0)
        d = (s[1:] * s[:-1].conj()).sum(axis=1)
        turns = np.r_[0, np.cumsum(np.angle(d) / (2 * np.pi) + 0.0575)]
        energy = np.linalg.norm(s, axis=1)
        c = np.flatnonzero((energy > 0.5) & (np.arange(len(f)) >= start - 20))
        hit = c[0] if c.size else start
        a = np.argmax(np.diff(uniform_filter1d(f, 7))[:300])
        b = np.argmin(np.diff(uniform_filter1d(f, 7)))
        for u in [start, hit, a]:
            for t in [peak, release, b]:
                results.extend(
                    [turns[t] - turns[u], turns[t] - turns[u] - 0.0575 * (t - u)]
                )
        for j, k in [
            (start - 20, start + 50),
            (start + 50, start + 200),
            (peak - 90, peak),
            (peak, peak + 60),
        ]:
            idx = np.clip(np.arange(j, k), 0, len(f) - 1)
            e = energy[idx]
            dt = np.diff(turns[idx])
            results.extend(
                [
                    e.mean(),
                    e.std(),
                    e.min(),
                    e.max(),
                    dt.mean(),
                    dt.std(),
                    dt.min(),
                    dt.max(),
                ]
            )
    return results


def signature(z):
    f = z[:, 4]
    v = z[:, 1]
    sm = uniform_filter1d(f, 7)
    active = np.flatnonzero(sm > 12)
    start = active[0] if active.size else 0
    stop = active[-1] if active.size else 0
    peak = v.argmax()
    # Temporal bins of the load envelope and the short-term fluctuation.
    u = z[:, [1, 4, 7]]
    ma = uniform_filter1d(u, 17, axis=0)
    sd = np.sqrt(np.maximum(uniform_filter1d(u**2, 17, axis=0) - ma**2, 0))
    a = np.column_stack([ma, sd])
    events = [
        a[np.clip(np.arange(-120, 145, 5) + k, 0, len(z) - 1)].ravel()
        for k in [start, peak, stop]
    ]
    return [*events, a[np.linspace(start, peak, 80).astype(int)].ravel()]


def signals(windows):
    on, peak, release, stroke = (
        np.stack(v) for v in zip(*(signature(z) for z in windows))
    )
    return (on, peak, release), (
        np.stack([timing(z) for z in windows]),
        on,
        peak,
        stroke,
        np.stack([orbit(z) for z in windows]),
    )


def similarity(train, target):
    kernels = []
    for x, v in zip(train, target):
        mu = x.mean(0)
        scale = np.maximum(x.std(0), 1e-7)
        ref = np.clip((x - mu) / scale, -3, 3)
        query = np.clip((v - mu) / scale, -3, 3)
        kernels.append(rbf_kernel(np.vstack((ref, query)), ref, gamma=0.4 / x.shape[1]))
    return np.mean(kernels, axis=0)


def compare(train, y, target):
    k = similarity(train, target)
    outputs = []
    for name in [*FAULTS, NORMAL]:
        model = SVC(kernel="precomputed", C=3, class_weight="balanced")
        model.fit(k[: len(y)], y == name)
        outputs.append(model.decision_function(k[len(y) :]))
    return softmax(2 * np.column_stack(outputs), axis=1)


def votes(fn, x, y, v):
    valid = np.empty((len(y), 4))
    for a, b in StratifiedKFold(5).split(x[0], y):
        valid[b] = fn([z[a] for z in x], y[a], [z[b] for z in x])
    return valid, fn(x, y, v)


def combine(phase, sv, events, stroke):
    # Rank faults from contact transitions. Check the winner against its own cutoff.
    ranking = 0.8 * phase + 0.1 * sv + 0.1 * events
    extra = 0.3 * phase + 0.4 * sv + 0.3 * stroke
    signal = np.column_stack(
        (ranking[:, 0] - 0.5 * ranking[:, 3], extra[:, 1], phase[:, 2])
    )
    return np.round(ranking, 9), np.round(signal, 9)


def cutoffs(rank, signal, y):
    proposed = candidates(rank)
    cuts = []
    for j, n in enumerate([67, 54, 141]):
        evidence = signal[(proposed == j) & (y == FAULTS[j]), j]
        if len(evidence) < n:
            raise ValueError("Unmet training recall constraint")
        cuts.append(float(np.sort(evidence)[-n]))
    return cuts


def decide(rank, signal, cuts):
    j = candidates(rank)
    return np.where(
        signal[np.arange(len(j)), j] >= np.array(cuts)[j], np.array(FAULTS)[j], NORMAL
    )


def fit(train, y, test):
    a, b = signals(train)
    u, v = signals(test)
    branches = [
        forest_votes(train, y, test),
        votes(support, views(train), y, views(test)),
        votes(compare, a, y, u),
        votes(compare, b, y, v),
    ]
    valid, held = [combine(*scores) for scores in zip(*branches)]
    limits = cutoffs(*valid, y)
    return limits, decide(*valid, limits), held


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train])
    cuts, validation, (r, s) = fit(
        [windows[k] for k in train], y, [windows[k] for k in test]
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
    (ROOT / "envelope.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "envelope.csv").open("w") as f:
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
