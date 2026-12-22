"""Replace held-out labels and require identical predictions from both methods."""

import csv
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import contact
import kernel
import phase
import seating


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

    expected_votes = phase_votes(phase.ROOT)
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(phase, "assignments", return_value=hidden),
        patch.object(phase, "ROOT", Path(tmp)),
        patch.object(phase, "score", return_value=None),
    ):
        phase.run(folder)
        assert phase_votes(Path(tmp)) == expected_votes
    expected_kernel = phase_votes(kernel.ROOT, "kernel.csv")
    with (
        tempfile.TemporaryDirectory() as tmp,
        patch.object(kernel, "assignments", return_value=hidden),
        patch.object(kernel, "ROOT", Path(tmp)),
        patch.object(kernel, "score", return_value=None),
    ):
        kernel.run(folder)
        assert phase_votes(Path(tmp), "kernel.csv") == expected_kernel
    print("Predictions unchanged with test labels masked")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
