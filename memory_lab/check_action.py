"""Reproduce stored RGB-D command and force examples and compare all group means."""

from pathlib import Path
import json, csv
import numpy as np
from PIL import Image
from .reprojection import Camera, View, predict
from .transport import forecast
from .action_test import aggregate


def check(root=Path(__file__).parent):
    out = root / "action"
    with (out / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    with (root / "results/trials.csv").open() as f:
        matched = {
            (r["seed"], r["angle_degrees"]): r
            for r in csv.DictReader(f)
            if r["condition"] == "post_action"
        }
    assert len(matched) == 48 and len(rows) == 96
    for row in rows:
        if row["condition"] == "standard":
            old = matched[row["seed"], row["turn"]]
            for a, b in [
                ("memory_mse", "memory_mse"),
                ("memory_object_mse", "memory_object_union_mse"),
            ]:
                np.testing.assert_allclose(float(row[a]), float(old[b]), atol=1e-10)
    for key in ["standard", "slippery"]:
        with np.load(out / (key + "-inputs.npz")) as d:
            h, w = d["rgb"].shape[1:3]
            views = [
                View(Camera(w, h, d["K"], p), r, z)
                for p, r, z in zip(d["calib"], d["rgb"], d["depth"], strict=True)
            ]
            q = Camera(w, h, d["K"], d["pose"])
            m = predict(views, q)[0]
            c = forecast(views, q, d["tcp"], d["jaws"])[0]
            a = forecast(views, q, d["tcp"], d["jaws"], d["forces"])[0]
            np.testing.assert_array_equal(
                forecast(views, q, d["tcp"], np.full_like(d["jaws"], 0.039))[0], m
            )
            for tag, y in [("memory", m), ("command", c), ("feedback", a)]:
                np.testing.assert_array_equal(
                    y, np.asarray(Image.open(out / (key + "-" + tag + ".png")))
                )
    assert json.loads((out / "summary.json").read_text()) == aggregate(rows)
    print(
        "Verified original matched controls, command and tactile forecasts, no-grasp control and group means."
    )


if __name__ == "__main__":
    check()
