"""Kinetic offline screwdriving diagnosis with torque-aligned windows."""

import csv
import itertools
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from benchmark import CHANNELS, LABELS, NORMAL, ROOT, alibi, score, shards


def align(z):
    changes = np.flatnonzero(np.diff(z[:, 1]))
    start = int(changes[0]) if changes.size else 0
    return z[np.clip(start + np.arange(-50, 950), 0, len(z) - 1)]


def describe(z):
    v = z[:, 1]
    changes = np.flatnonzero(np.diff(v))
    p = v.argmax()
    end = changes[-1] if changes.size else 0
    force = z[:, 4]
    r = [
        p,
        end,
        end - p,
        len(changes),
        z[:, 0].max(),
        v.max(),
        v.max() - z[:, 0].max(),
        np.sum(v),
        np.abs(np.diff(v)).sum(),
    ]
    for t in [0.1, 0.15, 0.2, 0.25, 0.3]:
        i = np.flatnonzero(v > t)
        r.extend([len(i), i[0] if len(i) else 0, i[-1] if len(i) else 0])
    for t in [5, 10, 15, 20, 25]:
        i = np.flatnonzero(abs(force) > t)
        r.extend([len(i), i[0] if len(i) else 0, i[-1] if len(i) else 0])
    for a, b in [(50, 200), (200, 450), (450, 550), (550, 650), (650, 850), (0, 1000)]:
        for u in [v[a:b], force[a:b]]:
            r.extend([u.mean(), u.std(), u.max(), u.min(), abs(np.diff(u)).mean()])
    # Torque updates can pause near seating. Measure pauses and spike timing.
    if len(changes):
        gaps = np.diff(changes, prepend=changes[0])
        j = gaps.argmax()
        r.extend([gaps[j], changes[j], changes[j] - gaps[j], np.sum(changes < p)])
    else:
        r.extend([0] * 4)
    for t in [0.5, 0.7, 0.9]:
        ix = np.flatnonzero(v >= v.max() * t)
        r.extend([ix[0], ix[-1], len(ix)])
    for a, b in [(50, 500), (500, 700), (50, 850)]:
        u = v[a:b]
        r.extend(
            [
                np.argmax(u),
                np.count_nonzero(np.diff(u)),
                np.percentile(u, 90),
                np.percentile(u, 99),
            ]
        )
    return r


SPLIT_HASH = "3f5107265b32dae23dad161c7ceca89ed2e8be6fd128f2ac0d57fd051afa20ae"


def assignments():
    path = ROOT / "split.csv"
    if sha256(path.read_bytes()).hexdigest() != SPLIT_HASH:
        raise ValueError("Expected the published AURSAD split")
    with path.open() as f:
        return {
            int(row["episode"]): (row["role"], row["label"])
            for row in csv.DictReader(f)
        }


def load(folder, rows):
    parts = {k: [] for k, (role, _) in rows.items() if role in ("train", "test")}
    for path in shards(folder):
        t = pq.read_table(path, columns=["episode_id", *CHANNELS])
        ids = t["episode_id"].to_numpy()
        signals = np.column_stack([t[c].to_numpy() for c in CHANNELS])
        cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        for a, b in itertools.pairwise(cuts):
            k = int(ids[a].split("_")[-1])
            if k in parts:
                parts[k].append(signals[a:b].copy())
    windows = {k: align(np.concatenate(v)) for k, v in parts.items()}
    if len({sha256(z.tobytes()).digest() for z in windows.values()}) != len(parts):
        raise ValueError("Repeated aligned input")
    return windows


def choose(probs, classes):
    weights = np.where(np.isin(classes, ["Damaged screw", "Extra part"]), 1.25, 1.0)
    return classes[np.argmax(probs * weights, axis=1)]


def run(folder):
    rows = assignments()
    windows = load(folder, rows)
    train = [k for k in windows if rows[k][0] == "train"]
    test = [k for k in windows if rows[k][0] == "test"]
    y = np.array([rows[k][1] for k in train])
    X = np.stack([windows[k] for k in train])
    features = np.array([describe(z) for z in X])
    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=4
    )
    cv = StratifiedKFold(5)
    oof = choose(
        cross_val_predict(model, features, y, cv=cv, method="predict_proba"),
        np.unique(y),
    )
    model.fit(features, y)
    templates = {k: np.median(X[y == k], axis=0) for k in LABELS}
    scale = np.maximum(
        1e-8, np.sqrt(np.mean((X[y == NORMAL] - templates[NORMAL]) ** 2, axis=(0, 1)))
    )
    pred = choose(
        model.predict_proba([describe(windows[k]) for k in test]), model.classes_
    )
    ranked, _, status, alert = zip(*(alibi(windows[k], templates, scale) for k in test))
    truth = np.array([rows[k][1] for k in test])
    results = {
        "labels": LABELS,
        "validation": score(y, oof),
        "contact": score(truth, pred),
        "aligned_alibi": score(truth, np.array(ranked)),
    }
    print(results)
    (ROOT / "contact.json").write_text(json.dumps(results, indent=2) + "\n")
    with (ROOT / "contact.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["episode", "truth", "contact", "aligned_alibi", "status", "alert"])
        w.writerows(zip(test, truth, pred, ranked, status, alert))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
