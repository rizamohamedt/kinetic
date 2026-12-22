"""Replace held-out labels and require identical predictions from both methods."""

import csv
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import contact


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
    print("Predictions unchanged with test labels masked")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
