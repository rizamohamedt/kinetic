"""A single operating point combining contact time and load oscillations."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, describe, load
from seating import fit, timing


def turns(z):
    f = z[:, 4]
    v = z[:, 1]
    m = z[:, 7]
    sm = np.convolve(f, np.ones(5) / 5, mode="same")
    active = np.flatnonzero(sm > 12)
    start = active[0] if active.size else 0
    stop = active[-1] if active.size else 0
    peak = v.argmax()
    # locate first hard stop and onset under load
    a = int(max(start, 80))
    r = []
    hard = np.flatnonzero((np.arange(len(v)) > a) & (v > 0.28))
    end = hard[0] if len(hard) else peak
    for u in (v, f, m):
        zz = u[np.clip(np.arange(a - 40, a + 550), 0, len(u) - 1)]
        carrier = np.exp(-2j * np.pi * np.arange(zz.size) * 0.0575)
        base = zz - np.convolve(zz, np.ones(19) / 19, mode="same")
        amp = np.convolve(base * carrier, np.hanning(49), mode="same") / 12
        angle = np.unwrap(np.angle(amp)) / (2 * np.pi) + 0.0575 * np.arange(len(amp))
        for b in [end, peak, stop]:
            j = np.clip(b - a + 40, 70, len(zz) - 1)
            r.extend([angle[j - 8] - angle[60], angle[j - 20] - angle[75]])
        r.extend(
            [
                np.std(np.diff(angle[70:420])),
                np.mean(abs(amp[70:420])),
                np.std(abs(amp[70:420])),
            ]
        )
        for i, j in [(15, 65), (65, 140), (140, 330), (330, 430), (430, 470)]:
            w = zz[i:j]
            r.extend([np.mean(w), np.std(w), np.ptp(w)])
    for u in [v, f, m]:
        for b in [end, peak]:
            w = u[np.clip(b + np.arange(-55, 21), 0, len(u) - 1)]
            r.extend(
                [
                    np.std(w[:50]),
                    np.mean(w[:50]),
                    np.ptp(w[:50]),
                    np.argmax(np.abs(np.diff(w))),
                    np.max(np.abs(np.diff(w))),
                ]
            )
    return r


def terminal(z):
    v = z[:, 1]
    f = z[:, 4]
    m = z[:, 7]
    peak = v.argmax()
    active = np.flatnonzero(np.convolve(f, np.ones(7) / 7, mode="same") > 12)
    on = active[0] if active.size else 0
    off = active[-1] if active.size else 0
    r = []
    for a in [peak, off, on]:
        i = np.clip(np.arange(a - 70, a + 60), 0, len(z) - 1)
        for x in (v[i], f[i], m[i]):
            r.extend(
                [
                    x[:50].mean(),
                    x[-40:].mean(),
                    x.max(),
                    x.min(),
                    x.argmax(),
                    x.argmin(),
                    np.diff(x).max(),
                    np.diff(x).min(),
                ]
            )
    for x in (v, m):
        y = x[on : max(on + 1, peak)]
        r.extend([y.mean(), y.std(), abs(np.diff(y)).sum(), np.median(y)])
    return r


FAULTS = LABELS[1:]


def candidates(p):
    return (p[:, :3] * [1.25, 1.5, 1.5]).argmax(1)


def thresholds(p, y):
    # Preserve the prior out-of-fold damaged and missing counts and gain
    # one extra part. Maximize each margin subject to that training constraint.
    margins = p[:, :3] - p[:, 3:]
    winner = candidates(p)
    cuts = []
    for i, n in enumerate([65, 51, 141]):
        values = margins[(y == FAULTS[i]) & (winner == i), i]
        if len(values) < n:
            raise ValueError("Training constraint infeasible")
        cuts.append(float(np.sort(values)[-n]))
    return cuts


def predict(p, cuts):
    j = candidates(p)
    margin = p[np.arange(len(p)), j] - p[:, 3]
    return np.where(margin >= np.array(cuts)[j], np.array(FAULTS)[j], NORMAL)


def forest_votes(train, y, test):
    base_oof, base_test, classes = fit(
        np.array([timing(z) for z in train]), y, np.array([timing(z) for z in test])
    )
    if list(classes) != [*FAULTS, NORMAL]:
        raise ValueError(classes)

    def train_forest(features, max_features):
        model = RandomForestClassifier(
            n_estimators=200,
            n_jobs=4,
            random_state=42,
            class_weight="balanced",
            max_features=max_features,
        )
        x = np.array([features(z) for z in train])
        oof = cross_val_predict(
            model, x, y, cv=StratifiedKFold(5), method="predict_proba"
        )
        model.fit(x, y)
        return oof, model.predict_proba([features(z) for z in test])

    contact_oof, contact_test = train_forest(describe, "sqrt")

    def expanded(z):
        return timing(z) + terminal(z) + turns(z)

    wave_oof, wave_test = train_forest(expanded, 0.25)
    validation = (wave_oof + (base_oof + contact_oof) / 2) / 2
    p = (wave_test + (base_test + contact_test) / 2) / 2
    return validation, p


def classify(train, y, test):
    validation, p = forest_votes(train, y, test)
    cut = thresholds(validation, y)
    return predict(p, cut), cut, predict(validation, cut), p


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train])
    labels, cuts, validation, p = classify(
        [windows[k] for k in train], y, [windows[k] for k in test]
    )
    truth = np.array([rows[k][1] for k in test])
    report = {
        "labels": LABELS,
        "margin_by_fault": dict(zip(FAULTS, cuts)),
        "validation": score(y, validation),
        "test": score(truth, labels),
    }
    print(report)
    (ROOT / "phase.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "phase.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["episode", "truth", "prediction", *FAULTS, NORMAL])
        w.writerows((k, l, g, *v) for k, l, g, v in zip(test, truth, labels, p))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
