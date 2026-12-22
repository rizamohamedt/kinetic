"""Offline physical assembly diagnosis on AURSAD."""

import csv
import itertools
import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
from alibi_robotics.engine import Trace, compare
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).parent
REV = "3bea3cfc10545d898604f93170108576fd46d518"
NORMAL = "Normal"
COUNTS = {
    NORMAL: 1420,
    "Damaged screw": 221,
    "Extra part": 183,
    "Missing screw": 218,
    "Damaged thread": 3,
}
LABELS = [k for k in COUNTS if k != "Damaged thread"]
CHANNELS = ["feedback_torque_tool", "effort_torque_tool"] + [
    f"effort_{name}_{i}" for name in ["force_cartesian", "current"] for i in range(6)
]
GRID = np.linspace(0, 1, 256)


def shards(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for line in (ROOT / "sha256.txt").read_text().splitlines():
        digest, name = line.split()
        file = folder / name
        if not file.exists():
            temp = file.with_suffix(".part")
            urlretrieve(
                f"https://huggingface.co/datasets/Forgis/FactoryNet/resolve/{REV}/data/{name}",
                temp,
            )
            if sha256(temp.read_bytes()).hexdigest() != digest:
                raise ValueError(name)
            temp.replace(file)
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        yield file


def episodes(files):
    # A cycle can straddle two parquet files. Preserve acquisition order.
    parts = {}
    labels = {}
    for file in files:
        t = pq.read_table(file, columns=["episode_id", "ctx_anomaly_label", *CHANNELS])
        ids = t["episode_id"].to_numpy()
        signals = np.column_stack([t[c].to_numpy() for c in CHANNELS])
        cuts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        for a, b in itertools.pairwise(cuts):
            key = int(ids[a].split("_")[-1])
            label = t["ctx_anomaly_label"][a].as_py()
            if (
                t["ctx_anomaly_label"][a:b].unique().to_pylist() != [label]
                or labels.setdefault(key, label) != label
            ):
                raise ValueError(key)
            if label is not None:
                parts.setdefault(key, []).append(signals[a:b].copy())
    for key in sorted(parts):
        raw = np.concatenate(parts[key])
        if not np.isfinite(raw).all():
            raise ValueError(key)
        yield (
            key,
            labels[key],
            np.column_stack(
                [np.interp(GRID, np.linspace(0, 1, len(raw)), v) for v in raw.T]
            ),
        )


def unique_roles(x, y):
    groups = {}
    for i, v in enumerate(x):
        groups.setdefault(sha256(v.tobytes()).hexdigest(), []).append(i)
    roles = np.full(len(y), "duplicate", dtype="U12")
    for rows in groups.values():
        if len(set(y[rows])) > 1:
            roles[rows] = "conflict"
        elif y[rows[0]] not in LABELS:
            roles[rows[0]] = "singleton"
        else:
            roles[rows[0]] = "keep"
    return roles


def split(y):
    roles = np.full(len(y), "train", dtype="U5")
    for name in LABELS:
        ids = np.flatnonzero(y == name)
        count = len(ids)
        assert count >= 20
        cut = 3 * count // 4
        roles[ids[cut:]] = "test"
        if count >= 20:
            roles[ids[cut - 5 : cut]] = "gap"

    return roles


def features(x):
    # Include transient loads and sustained contact at multiple time scales.
    blocks = []
    for n in (1, 4, 16):
        z = x.reshape(len(x), n, -1, x.shape[-1])
        for stat in (
            z.mean(2),
            z.std(2),
            z.min(2),
            z.max(2),
            np.abs(np.diff(z, axis=2)).mean(2),
        ):
            blocks.append(stat.reshape(len(x), -1))
    return np.column_stack(blocks)


def alibi(x, templates, scale):
    def predict(onset):
        return 0, ((k, k, v) for k, v in templates.items() if k != NORMAL)

    trace = Trace(np.linspace(0, 1, len(x)), np.zeros(len(x)), x, "AURSAD")
    report, _ = compare(trace, templates[NORMAL], scale, CHANNELS, predict)
    best = NORMAL
    if report["branches"]:
        first = report["branches"][0]
        if first["fit"] < report["nominal_fit"]:
            best = first["family"]
    nearest = min(templates, key=lambda k: np.mean(((templates[k] - x) / scale) ** 2))
    return best, nearest, report["status"], int(report["index"] is not None)


def score(y, p):
    report = classification_report(
        y, p, labels=LABELS, output_dict=True, zero_division=0
    )
    return {
        "correct": int(np.sum(y == p)),
        "macro_f1": report["macro avg"]["f1-score"],
        "matrix": confusion_matrix(y, p, labels=LABELS).tolist(),
        "faults_detected": int(((y != NORMAL) & (p != NORMAL)).sum()),
        "false_alarms": int(((y == NORMAL) & (p != NORMAL)).sum()),
    }


def run(folder):
    ids, y, x = map(np.asarray, zip(*episodes(shards(folder))))
    from collections import Counter

    if Counter(y) != COUNTS:
        raise ValueError("Unexpected source distribution")
    roles = unique_roles(x, y)
    keep = roles == "keep"
    roles[keep] = split(y[keep])
    print(Counter(roles), flush=True)
    with (ROOT / "split.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["episode", "label", "role"])
        w.writerows(zip(ids, y, roles))
    train, test = roles == "train", roles == "test"

    def fingerprints(rows):
        return {sha256(v.tobytes()).digest() for v in rows}

    if fingerprints(x[train]) & fingerprints(x[test]):
        raise ValueError("Duplicate traces")
    templates = {k: np.median(x[train & (y == k)], axis=0) for k in LABELS}
    scale = np.maximum(
        1e-8,
        np.sqrt(
            np.mean((x[train & (y == NORMAL)] - templates[NORMAL]) ** 2, axis=(0, 1))
        ),
    )
    model = ExtraTreesClassifier(
        n_estimators=300, class_weight="balanced", random_state=42, n_jobs=4
    )
    model.fit(features(x[train]), y[train])
    kinetic = model.predict(features(x[test]))
    ranked, nearest, status, alert = zip(*(alibi(v, templates, scale) for v in x[test]))
    truth = y[test]
    result = {
        name: score(truth, np.asarray(p))
        for name, p in [
            ("kinetic", kinetic),
            ("alibi_rank", ranked),
            ("nearest", nearest),
        ]
    }
    result["alibi_onset"] = {k: int(sum(np.asarray(alert)[truth == k])) for k in LABELS}
    result["labels"] = LABELS
    print(json.dumps(result))
    (ROOT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (ROOT / "predictions.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "episode",
                "truth",
                "kinetic",
                "alibi_rank",
                "nearest",
                "alibi_status",
                "alibi_alert",
            ]
        )
        w.writerows(zip(ids[test], truth, kinetic, ranked, nearest, status, alert))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
