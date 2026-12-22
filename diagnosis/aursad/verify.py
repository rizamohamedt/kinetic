"""Check published assignments, predictions and metrics without the raw logs."""

import csv
import json
from collections import Counter

import numpy as np

import envelope
import transfer
from benchmark import COUNTS, LABELS, ROOT, score, split, unique_roles
from kernel import decide
from phase import FAULTS, candidates, predict


def read(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def alarm_bound(truth, inputs, checks, budget=3):
    """Audit fixed rankings. No decision thresholds are fitted or returned."""
    proposed = np.array(FAULTS)[candidates(inputs)]
    caps = []
    for j, label in enumerate(FAULTS):
        group = proposed == label
        healthy = checks[group & (truth == LABELS[0]), j]
        correct = checks[group & (truth == label), j]
        # Accepting a true diagnosis also accepts all normal scores at least as high.
        costs = (healthy[:, None] >= correct[None, :]).sum(axis=0)
        caps.append([int(np.sum(costs <= k)) for k in range(budget + 1)])
    bound = max(
        caps[0][a] + caps[1][b] + caps[2][budget - a - b]
        for a in range(budget + 1)
        for b in range(budget - a + 1)
    )
    return caps, bound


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
        ("envelope", "cutoffs", envelope.decide),
        ("transfer", "cutoffs", transfer.decide),
        ("trio", "cutoffs", transfer.decide),
        ("knot", "cutoffs", transfer.decide),
        ("temporal", "cutoffs", transfer.decide),
        ("fusion", "cutoffs", transfer.decide),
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
        if stem in ("envelope", "transfer", "fusion", "temporal", "knot", "trio"):
            checks = np.array(
                [[float(row["check_" + k]) for k in FAULTS] for row in votes]
            )
            if stem == "knot":
                weights = np.exp(np.column_stack([checks, np.zeros(len(checks))]))
                np.testing.assert_array_equal(
                    inputs, np.round(weights / weights.sum(1, keepdims=True), 10)
                )
            if stem == "temporal":
                assert np.array_equal(inputs[:, :3], checks)
            decisions = classifier(inputs, checks, margins)
            caps, bound = alarm_bound(truth, inputs, checks)
            if stem == "trio":
                assert bound == 76

                # Independently replay the ensemble from published component scores.
                def columns(name, keys):
                    return np.array(
                        [[float(row[k]) for k in keys] for row in read(name + ".csv")]
                    )

                keys = [*FAULTS, LABELS[0]]
                n, k, p = [columns(name, keys) for name in ("knot", "kernel", "phase")]
                m = columns("knot", ["check_" + name for name in FAULTS])
                sv = 4 * k - 3 * p
                expected = np.column_stack(
                    (
                        m[:, 0] + 0.25 * (k[:, 0] + p[:, 0] - k[:, 3] - p[:, 3]),
                        0.8 / (1 + np.exp(-m[:, 1])) + 0.2 * (sv[:, 1] - sv[:, 3]),
                        0.8 * n[:, 2] + 0.2 * (p[:, 2] - p[:, 3]),
                    )
                )
                np.testing.assert_allclose(
                    inputs, 0.2 * n + 0.5 * k + 0.3 * p, rtol=0, atol=5.1e-9
                )
                np.testing.assert_allclose(checks, expected, rtol=0, atol=5.1e-8)
            if stem == "envelope":
                assert caps == [[7, 9, 22, 24], [12, 12, 12, 15], [14, 37, 49, 49]]
                assert bound == 71
            if stem == "knot":
                proposed = np.array(FAULTS)[candidates(inputs)]
                assert [
                    int(np.sum((proposed == label) & (truth == label)))
                    for label in FAULTS
                ] == [32, 13, 49]
                assert bound == 71
            if stem == "fusion":
                assert bound == 66
            print(stem, "three-alarm upper bound", bound, caps)
        else:
            decisions = classifier(inputs, margins)
        assert list(decisions) == [row["prediction"] for row in votes]
        assert score(truth, decisions) == report["test"]
    phase_labels = np.array([r["prediction"] for r in read("phase.csv")])
    transfer_labels = np.array([r["prediction"] for r in read("transfer.csv")])
    normal = truth == LABELS[0]
    either_correct = (phase_labels == truth) | (transfer_labels == truth)
    assert np.sum(normal & ~either_correct) == 8
    assert np.sum(~normal & either_correct) == 93
    print("Verified", len(predictions), "held-out predictions")


if __name__ == "__main__":
    main()
