"""Transfer temporal filters from independent industrial torque traces."""

import csv
import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from scipy.linalg import eigh, solve
from scipy.special import softmax
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer

from benchmark import LABELS, NORMAL, ROOT, score
from contact import assignments, load
from kernel import kernel_votes
from phase import FAULTS, candidates
from seating import timing

SOURCE = "https://zenodo.org/records/15393134/files/s03_variations-in-assembly-conditions-1.zip"
DIGEST = "be17b11b7726bd22ba05183cf48983fbdd2b0090f79a1d201adef0d195c1f0d3"


def source_filters(folder):
    path = folder / "assembly.zip"
    if not path.exists():
        temp = path.with_suffix(".part")
        urlretrieve(SOURCE, temp)
        if sha256(temp.read_bytes()).hexdigest() != DIGEST:
            raise ValueError("Bad source download")
        temp.replace(path)
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected training archive")
    signals = []
    groups = [[], [], []]
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".json"):
                continue
            d = json.loads(z.read(name))
            t = np.array(
                [v for s in d["tightening steps"] for v in s["graph"]["torque values"]],
                float,
            )
            if len(t) < 17 or not np.isfinite(t).all() or t.std() == 0:
                raise ValueError(name)
            signals.append(t)
            code = name.split("/")[1][:3]
            if code in ["001", "002", "003", "004", "101", "102", "103", "202", "203"]:
                groups[int(code[0])].append(t)
    if len(signals) != 1700 or list(map(len, groups)) != [500, 150, 150]:
        raise ValueError("Unexpected S03 data")
    return basis(signals), contrast(groups)


def basis(signals, k=13):
    cov = np.zeros((k, k))
    for s in signals:
        t = np.interp(np.linspace(0, 1, 512), np.linspace(0, 1, len(s)), s)
        for step in [1, 3, 7]:
            w = np.lib.stride_tricks.sliding_window_view(t[::step], k)
            x = (w - w.mean(1, keepdims=True)) / (
                w.std(1, keepdims=True) + 0.005 * t.std()
            )
            cov += x.T @ x / len(w)
    _, vec = np.linalg.eigh(cov)
    return vec[:, ::-1][:, :6].copy()


def contrast(groups):
    Cs = []
    for group in groups:
        c = np.eye(17) * 0.0001
        for t in group:
            a = np.interp(np.linspace(0, 1, 512), np.linspace(0, 1, len(t)), t)
            for d in [1, 3, 7]:
                w = np.lib.stride_tricks.sliding_window_view(a[::d], 17)
                r = w - w.mean(1, keepdims=True)
                r /= np.maximum(r.std(1, keepdims=True), 0.01 * t.std())
                c += r.T @ r / len(r)
        Cs.append(c / len(group))
    basis = []
    for c in Cs[1:]:
        _, V = eigh(c + np.eye(17) * 0.001, Cs[0] + np.eye(17) * 0.001)
        basis.append(V[:, [0, 1, -2, -1]])
    return np.column_stack(basis)


def project(z, B):
    half = len(B) // 2
    channels = z[:, [1, 4, 7]]
    peak = np.argmax(z[:, 1])
    load = np.flatnonzero(np.convolve(z[:, 4], np.ones(7) / 7, mode="same") > 12)
    on, off = (load[0], load[-1]) if load.size else (0, 0)
    res = []
    for d in [1, 3, 7]:
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(channels, ((half * d, half * d), (0, 0)), mode="edge"),
            2 * half * d + 1,
            axis=0,
        )[:, :, ::d]
        filtered = np.abs((windows - windows.mean(2, keepdims=True)) @ B)
        group = []
        for a, b in [
            (0, 800),
            (on - 45, on + 60),
            (on + 60, max(on + 90, peak - 60)),
            (peak - 60, peak + 20),
            (off - 50, off + 40),
        ]:
            u = filtered[np.clip(np.arange(a, b), 0, len(z) - 1)]
            group.extend([u.mean(0), u.max(0), u.std(0)])
        global_max = filtered[:800].argmax(0)
        group.extend([global_max, global_max - on, global_max - peak])
        res.append(np.ravel(group))
    return np.stack(res)


def inputs(windows, filters):
    t = np.array([timing(z) for z in windows])
    result = [t, t[:, :13]]
    for b in filters:
        result.extend(np.stack([project(z, b) for z in windows]).transpose(1, 0, 2))
    return result


def ridge(train, y, test, *, weights=(2, 2, 1, 1, 1, 1, 1, 1)):
    ks = []
    for x, v in zip(train, test):
        qt = QuantileTransformer(n_quantiles=100)
        a = qt.fit_transform(x)
        ks.append(rbf_kernel(np.vstack([a, qt.transform(v)]), a, gamma=4 / x.shape[1]))
    k = np.average(ks, axis=0, weights=weights)
    n = len(y)
    targets = (y[:, None] == np.array([*FAULTS, NORMAL])).astype(float)
    weights = solve(k[:n] + 0.1 * np.eye(n), targets, assume_a="pos")
    return softmax(4 * (k[n:] @ weights), axis=1)


def combine(old, new):
    rank = 0.6 * old + 0.4 * new
    confirm = 0.2 * old + 0.8 * new
    checks = np.column_stack(
        [confirm[:, 0] - confirm[:, 3], confirm[:, 1] - 0.5 * confirm[:, 3], old[:, 2]]
    )
    return np.round(rank, 9), np.round(checks, 9)


def decide(rank, checks, cuts):
    j = candidates(rank)
    return np.where(
        checks[np.arange(len(j)), j] >= np.asarray(cuts)[j],
        np.asarray(FAULTS)[j],
        NORMAL,
    )


def fit(train, y, test, filters):
    x = inputs(train, filters)
    valid = np.zeros((len(y), 4))
    for a, b in StratifiedKFold(5).split(x[0], y):
        valid[b] = ridge([v[a] for v in x], y[a], [v[b] for v in x])
    old, baseline = kernel_votes(train, y, test)
    rank, checks = combine(old, valid)
    winner = candidates(rank)
    cuts = []
    for j, n in enumerate([67, 54, 141]):
        values = checks[(winner == j) & (y == FAULTS[j]), j]
        if len(values) < n:
            raise ValueError("Training constraint not met")
        cuts.append(float(np.sort(values)[-n]))
    return (
        cuts,
        decide(rank, checks, cuts),
        combine(baseline, ridge(x, y, inputs(test, filters))),
    )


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
    (ROOT / "transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    with (ROOT / "transfer.csv").open("w") as f:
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
