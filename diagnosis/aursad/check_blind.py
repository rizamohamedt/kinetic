"""Replace held-out labels and require identical predictions from every model."""

import csv
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import contact
import envelope
import fusion
import kernel
import knot
import phase
import seating
import temporal
import transfer
import trio


def outputs(path):
    with (path / "contact.csv").open() as f:
        return [
            (r["episode"], r["contact"], r["aligned_alibi"], r["alert"], r["status"])
            for r in csv.DictReader(f)
        ]


def check(folder):
    rows = contact.assignments()
    hidden = {
        k: (role, label if role == "train" else contact.NORMAL)
        for k, (role, label) in rows.items()
    }
    expected = outputs(contact.ROOT)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(contact, "assignments", return_value=hidden),
        patch.object(contact, "ROOT", Path(tmp)),
        patch.object(contact, "score", return_value=None),
    ):
        contact.run(folder)
        assert outputs(Path(tmp)) == expected

    def modes(root):
        with (root / "seating.csv").open() as f:
            return [
                {k: v for k, v in row.items() if k != "truth"}
                for row in csv.DictReader(f)
            ]

    expected_modes = modes(seating.ROOT)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(seating, "assignments", return_value=hidden),
        patch.object(seating, "ROOT", Path(tmp)),
        patch.object(seating, "score", return_value=None),
    ):
        seating.run(folder)
        assert modes(Path(tmp)) == expected_modes

    def phase_votes(root, name="phase.csv"):
        with (root / name).open() as f:
            return [
                {k: v for k, v in row.items() if k != "truth"}
                for row in csv.DictReader(f)
            ]

    for model, name in [
        (trio, "trio.csv"),
        (knot, "knot.csv"),
        (temporal, "temporal.csv"),
        (fusion, "fusion.csv"),
        (transfer, "transfer.csv"),
        (envelope, "envelope.csv"),
        (phase, "phase.csv"),
        (kernel, "kernel.csv"),
    ]:
        expected_scores = phase_votes(model.ROOT, name)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(model, "assignments", return_value=hidden),
            patch.object(model, "ROOT", Path(tmp)),
            patch.object(model, "score", return_value=None),
        ):
            model.run(folder)
            assert phase_votes(Path(tmp), name) == expected_scores
    print("Predictions unchanged with test labels masked")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
