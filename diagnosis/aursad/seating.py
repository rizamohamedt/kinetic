"""Compare fixed decisions from a torque and axial-load classifier."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from benchmark import LABELS, ROOT, score
from contact import assignments, describe, load


def timing(z):
    v = z[:, 1]
    axial = z[:, 4]
    smoothed = np.convolve(axial, np.ones(7) / 7, mode="same")
    active = np.flatnonzero(smoothed > 12)
    start = active[0] if active.size else 0
    stop = active[-1] if active.size else 0
    changes = np.flatnonzero(np.diff(v))
    end = changes[-1] if changes.size else 0
    peak = v.argmax()
    r = [
        start,
        stop,
        stop - start,
        peak,
        peak - start,
        stop - peak,
        end,
        len(changes),
        end - peak,
        z[:, 0].max(),
        v.max(),
        axial.std(),
        axial.max(),
    ]
    for t in [0.15, 0.2, 0.3, 0.4]:
        i = np.flatnonzero(v > t)
        j = i[0] if i.size else 0
        r.extend([j, j - start, len(i)])
    for a, b in [(50, 200), (200, 450), (450, 550), (550, 650), (50, 850)]:
        for u in [v[a:b], axial[a:b]]:
            r.extend([u.mean(), u.std(), abs(np.diff(u)).mean()])
    return r


def calibrate(probs, y, classes):
    # Pick one cutoff per fault on out-of-fold training predictions only.
    winner = classes[probs.argmax(1)]
    confidence = probs.max(1)
    limits = [(0, 0, {})]
    for name in classes:
        if name == "Normal":
            continue
        options = []
        for t in np.unique(np.r_[confidence[winner == name], 1.01]):
            fired = (winner == name) & (confidence >= t)
            alarms = int(np.sum(fired & (y == "Normal")))
            hits = int(np.sum(fired & (y == name)))
            if alarms <= 6:
                options.append((alarms, hits, float(t)))
        best = {}
        for prior, hits_so_far, rule in limits:
            for fp, tp, t in options:
                n = prior + fp
                if n <= 6 and (n not in best or best[n][1] <= hits_so_far + tp):
                    best[n] = (n, hits_so_far + tp, {**rule, name: t})
        limits = list(best.values())
    return max(limits, key=lambda r: (r[1], -r[0]))[2]


def strict(probs, classes, rule):
    labels = classes[probs.argmax(1)]
    return np.where(
        probs.max(1) >= [rule.get(k, 0.0) for k in labels], labels, "Normal"
    )


def decisions(p, classes, rule):
    if list(classes) != ["Damaged screw", "Extra part", "Missing screw", "Normal"]:
        raise ValueError(classes)
    return {
        "balanced": classes[(p * [0.9, 1, 1.5, 1]).argmax(1)],
        "extra": classes[(p * [0.9, 1.6, 1.5, 1]).argmax(1)],
        "strict": strict(p, classes, rule),
    }


def fit(train, y, test):
    model = RandomForestClassifier(
        n_estimators=300,
        n_jobs=4,
        random_state=42,
        class_weight="balanced",
        max_features=0.3,
    )
    oof = cross_val_predict(
        model, train, y, cv=StratifiedKFold(5), method="predict_proba"
    )
    model.fit(train, y)
    return oof, model.predict_proba(test), model.classes_


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train])
    oof, probs, classes = fit(
        np.array([timing(windows[k]) for k in train]),
        y,
        np.array([timing(windows[k]) for k in test]),
    )
    forest = RandomForestClassifier(
        n_estimators=200, n_jobs=4, random_state=42, class_weight="balanced"
    )
    x = np.array([describe(windows[k]) for k in train])
    old_oof = cross_val_predict(
        forest, x, y, cv=StratifiedKFold(5), method="predict_proba"
    )
    forest.fit(x, y)
    assert np.array_equal(classes, forest.classes_)
    old = forest.predict_proba([describe(windows[k]) for k in test])
    rule = {
        "single": calibrate(oof, y, classes),
        "blend": calibrate((oof + old_oof) / 2, y, classes),
    }

    def evaluate(p, q):
        out = decisions(p, classes, rule["single"])
        combined = (p + q) / 2
        out["blend"] = classes[(combined * [1.25, 1.5, 1.5, 1]).argmax(1)]
        out["blend_strict"] = strict(combined, classes, rule["blend"])
        return out

    pred = evaluate(probs, old)
    validation = evaluate(oof, old_oof)
    truth = np.array([rows[k][1] for k in test])
    results = {
        "labels": LABELS,
        "cutoffs": rule,
        "validation": {k: score(y, v) for k, v in validation.items()},
        "test": {k: score(truth, v) for k, v in pred.items()},
    }
    print(results)
    (ROOT / "seating.json").write_text(json.dumps(results, indent=2) + "\n")
    with (ROOT / "seating.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["episode", "truth", *pred])
        w.writerows(zip(test, truth, *pred.values()))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
