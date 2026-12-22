"""Cross-check paired CSVs and tie their hashes to the revised controller sources."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from control_lab.precision import BLOCKS, PLANS, summarize
from trials import config

ROOT = Path(__file__).resolve().parents[1]
PRIOR = ROOT / "control_lab" / "results"
CURRENT = PRIOR / "precision"
CHANGED = ["studio_engine/engine.py", "studio_engine/world.py", "studio_engine/scene.py",
           "control_lab/grip.py", "control_lab/precision.py"]


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify(record=False):
    saved = json.loads((CURRENT / "summary.json").read_text())
    assert set(saved) == set(BLOCKS)
    for name, (start, stress) in BLOCKS.items():
        rows = read(CURRENT / (name + ".csv"))
        assert len(rows) == 1000 and summarize(rows) == saved[name]
        for i, row in enumerate(rows):
            expected = config(i + start - 100001, stress)
            assert all(row[k] == str(v) for k,v in expected.items())
            for plan in PLANS:
                assert row[plan + "_success"] in ("True", "False")
                assert (row[plan + "_success"] == "True") == (row[plan + "_reason"] == "ok")
        if name in ("stress", "standard"):
            for plan, folder in (("standard", ROOT / "tests"), ("firm", PRIOR)):
                old = read(folder / (name + ".csv"))
                for a, b in zip(old, rows, strict=True):
                    assert a["seed"] == b["seed"]
                    for key in ("success", "reason", "max_lift", "goal_error", "duration",
                                "final_tilt_deg", "peak_force"):
                        assert a[key] == b[plan+"_"+key], (name, plan, a["seed"], key)
        if name == "stress2":
            old = read(PRIOR / "heldout.csv")
            for a, b in zip(old, rows, strict=True):
                assert all(b[k] == v for k, v in a.items())
    files = CHANGED + [f"control_lab/results/precision/{name}.csv" for name in BLOCKS]
    hashes = {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in files}
    receipt = CURRENT / "hashes.json"
    if record:
        receipt.write_text(json.dumps(hashes, indent=2) + "\n")
    assert json.loads(receipt.read_text()) == hashes
    print("Verified 12,000 outcomes, with matched prior controller measurements on 3,000 pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true", help="Record a new checked source manifest")
    verify(parser.parse_args().record)
