"""Replay the first scene and audit the benchmark using NumPy and Pillow alone."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .reprojection import Camera, View, predict


def replay(path):
    """Recreate all four predictions solely from the archived source observations."""
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"rgb", "depth", "poses", "K", "query_pose"}:
            raise ValueError("Unexpected source fields")
        rgb, depth, poses, intrinsic = (data[k] for k in ("rgb", "depth", "poses", "K"))
        h, w = depth.shape[1:]
        query = Camera(w, h, intrinsic, data["query_pose"])
    assert len(rgb) == len(depth) == len(poses) == 7
    assert np.all(
        np.linalg.norm(poses[:, :3, 3] - query.camera_to_world[:3, 3], axis=1) > 0.04
    )
    inputs = [
        View(Camera(w, h, intrinsic, mat), a, d)
        for a, d, mat in zip(rgb, depth, poses, strict=True)
    ]
    bundles = {
        "latest": inputs[-1:],
        "recent4": inputs[-4:],
        "one_prior": inputs[2:3],
        "memory": inputs[:3] + inputs[-1:],
    }
    return {name: predict(views, query) for name, views in bundles.items()}


def validate(root):
    rows = list(csv.DictReader((root / "trials.csv").read_text().splitlines()))
    info = json.loads((root / "summary.json").read_text())
    first = min(int(r["seed"]) for r in rows)
    per_scene = sorted({int(r["seed"]) for r in rows})
    identifiers = {
        (int(r["seed"]), r["condition"], int(r["angle_degrees"])) for r in rows
    }
    assert len(identifiers) == len(rows) == 4 * info["scenes"]
    assert identifiers == {
        (s, c, a)
        for s in per_scene
        for c in ("static", "post_action")
        for a in (25, 45)
    }
    assert all(int(r["latest_object_pixels"]) == 0 for r in rows)
    for angle in (25, 45):
        example = root / "examples" / f"seed-{first}-turn-{angle}"
        rendered = replay(example / "inputs.npz")
        # All predictions are finished before comparisons to the saved targets.
        for method, (img, cover) in rendered.items():
            np.testing.assert_array_equal(
                img, np.asarray(Image.open(example / (method + ".png")))
            )
            for row in rows:
                if int(row["seed"]) != first or int(row["angle_degrees"]) != angle:
                    continue
                target = np.asarray(Image.open(example / (row["condition"] + ".png")))
                mse = np.mean((target.astype(float) - img) ** 2)
                np.testing.assert_allclose(mse, float(row[method + "_mse"]), rtol=1e-10)
                np.testing.assert_allclose(
                    cover.mean(), float(row[method + "_covered_fraction"])
                )
    for label, cfg in info["groups"].items():
        cond, turn = label.rsplit("_", 1)
        subset = [
            r
            for r in rows
            if cond in ("both", r["condition"]) and turn in ("both", r["angle_degrees"])
        ]
        assert len(subset) == cfg["pairs"]
        for method in ("latest", "recent4", "one_prior", "memory"):
            mse = np.mean([float(r[method + "_mse"]) for r in subset])
            np.testing.assert_allclose(mse, cfg[method + "_pooled_mse"])
            np.testing.assert_allclose(
                10 * np.log10(65025 / mse), cfg[method + "_pooled_psnr_db"]
            )
            for region in (
                "object_union",
                "changed",
                "object",
                "last_visible",
                "last_hidden",
            ):
                key = method + "_" + region
                weights = [int(r[region + "_pixels"]) for r in subset]
                values = [float(r[key + "_mse"] or 0) for r in subset]
                if sum(weights):
                    np.testing.assert_allclose(
                        np.average(values, weights=weights), cfg[key + "_pooled_mse"]
                    )
    print(
        "Both input archives reproduce the saved RGB predictions. All group MSEs match the CSV."
    )


def _identity():
    # An ideal camera should reconstruct a coincident plane, including its edges.
    rgb = np.random.default_rng(7).integers(0, 256, size=(13, 17, 3), dtype=np.uint8)
    camera = Camera(
        17, 13, np.array([[15.0, 0, 8], [0, 15.0, 6], [0, 0, 1]]), np.eye(4)
    )
    surface = View(camera, rgb, np.ones((13, 17)))
    far = View(camera, 255 - rgb, np.full((13, 17), 2.0))
    pred, hit = predict([far, surface], camera)
    np.testing.assert_array_equal(pred, rgb)
    assert hit.all()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).parent / "results"
    )
    _identity()
    validate(parser.parse_args().results)
