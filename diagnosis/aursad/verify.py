"""Check published assignments, predictions and metrics without the raw logs."""

import csv
import json
from collections import Counter

import numpy as np

from benchmark import COUNTS, LABELS, ROOT, score, split, unique_roles
from kernel import decide
from phase import FAULTS, predict


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def main():
    rows = read("split.csv")
    assert Counter(r["label"] for r in rows) == COUNTS
    assert len({r["episode"] for r in rows}) == len(rows)
    kept = [r for r in rows if r["role"] in ("train", "gap", "test")]
    assert np.array_equal(
        split(np.array([r["label"] for r in kept])), [r["role"] for r in kept]
    )
    predictions = read("predictions.csv")
    assert [(r["episode"], r["truth"]) for r in predictions] == [
        (r["episode"], r["label"]) for r in kept if r["role"] == "test"
    ]
    metrics = json.loads((ROOT / "results.json").read_text())
    truth = np.array([r["truth"] for r in predictions])
    for key in ["kinetic", "alibi_rank", "nearest"]:
        assert score(truth, np.array([r[key] for r in predictions])) == metrics[key]
    for label in LABELS:
        assert (
            sum(int(r["alibi_alert"]) for r in predictions if r["truth"] == label)
            == metrics["alibi_onset"][label]
        )
    assert list(
        unique_roles(
            np.array([[1], [1], [2], [2], [3]]),
            np.array([LABELS[0]] * 3 + [LABELS[1], "Damaged thread"]),
        )
    ) == ["keep", "duplicate", "conflict", "conflict", "singleton"]
    contact = read("contact.csv")
    assert [(r["episode"], r["truth"]) for r in contact] == [
        (r["episode"], r["truth"]) for r in predictions
    ]
    summary = json.loads((ROOT / "contact.json").read_text())
    for name in ("contact", "aligned_alibi"):
        assert score(truth, np.array([r[name] for r in contact])) == summary[name]
    modes = read("seating.csv")
    assert [(r["episode"], r["truth"]) for r in modes] == [
        (r["episode"], r["truth"]) for r in predictions
    ]
    metrics = json.loads((ROOT / "seating.json").read_text())
    for name, expected in metrics["test"].items():
        assert score(truth, np.array([r[name] for r in modes])) == expected
        assert metrics["validation"][name]["false_alarms"] <= 6 or not name.endswith(
            "strict"
        )
    for stem, cutoff_field, classifier in [
        ("phase", "margin_by_fault", predict),
        ("kernel", "cutoffs", decide),
    ]:
        votes = read(f"{stem}.csv")
        assert [(r["episode"], r["truth"]) for r in votes] == [
            (r["episode"], r["truth"]) for r in predictions
        ]
        report = json.loads((ROOT / f"{stem}.json").read_text())
        margins = [report[cutoff_field][k] for k in FAULTS]
        inputs = np.array(
            [[float(row[k]) for k in [*FAULTS, LABELS[0]]] for row in votes]
        )
        assert np.allclose(inputs.sum(1), 1) and (inputs >= 0).all()
        decisions = classifier(inputs, margins)
        assert list(decisions) == [row["prediction"] for row in votes]
        assert score(truth, decisions) == report["test"]
    print("Verified", len(predictions), "held-out predictions")


if __name__ == "__main__":
    main()
