"""Run the fixed tabletop RGB-D revisit experiment locally, without fitting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from .apparatus import (
    ANGLES,
    FIRST_SEED,
    METHODS,
    N_SCENES,
    Sensor,
    camera_path,
    simulate_scene,
)
from .reprojection import View, backproject, predict, project


def _visible(query: View, source: View):
    """Scoring only. Is each query surface geometrically supported by the source?"""
    xyz = backproject(query.depth, query.camera)
    xy, z = project(xyz, source.camera)
    u, v = np.rint(xy).astype(np.int64).T
    ok = (
        (z > 0)
        & (query.depth.ravel() > 0)
        & (u >= 0)
        & (v >= 0)
        & (u < source.camera.width)
        & (v < source.camera.height)
    )
    idx = np.flatnonzero(ok)
    actual = source.depth[v[idx], u[idx]]
    ok[idx] = (actual > 0) & (
        np.abs(actual - z[idx]) <= np.maximum(0.005, 0.01 * z[idx])
    )
    return ok.reshape(query.depth.shape)


def _evaluate(meta, query, masks, sources, predictions):
    """Compute every metric after predictions. These masks never reach the renderer."""
    seen = _visible(query, sources[-1])
    unseen = ~seen
    row = dict(meta)
    row["last_visible_fraction"] = seen.mean()
    row["memory_visible_fraction"] = np.logical_or.reduce(
        [_visible(query, x) for x in sources]
    ).mean()
    masks = dict(masks, last_visible=seen, last_hidden=unseen)
    row.update({name + "_pixels": int(mask.sum()) for name, mask in masks.items()})
    for method, (out, covered) in predictions.items():
        delta = out.astype(np.float64) - query.rgb
        square = np.mean(delta * delta, axis=2)
        mse = float(square.mean())
        row[method + "_mse"] = mse
        row[method + "_psnr_db"] = 10 * np.log10(255**2 / mse)
        row[method + "_covered_fraction"] = covered.mean()
        for name, mask in masks.items():
            row[method + "_" + name + "_mse"] = (
                float(square[mask].mean()) if mask.any() else ""
            )
    row["latest_over_memory_mse"] = row["latest_mse"] / row["memory_mse"]
    return row


def run_scene(index, examples=None):
    cfg, scene, model, initial, after, success, distance = simulate_scene(index)
    target, bank, paths = camera_path(cfg, scene)
    preds, recent, counts = {}, {}, {}
    with Sensor(model, target) as sensor:
        stored = [sensor.render(initial, cam) for cam in bank]
        for angle, cameras in paths.items():
            views = [sensor.render(initial, c) for c in cameras[:-1]]
            last, old_object = sensor.render(initial, cameras[-1], mask=True)
            views.append(last)
            recent[angle] = views
            counts[angle] = int(old_object.sum())
            controls = {
                "latest": [last],
                "recent4": views,
                "one_prior": [stored[-1]],
                "memory": stored + [last],
            }
            preds[angle] = {key: predict(v, target) for key, v in controls.items()}
        # Only now render either target. The two outcomes use IDENTICAL predictions.
        fixed, original_mask = sensor.render(initial, target, mask=True)
        changed, current_mask = sensor.render(after, target, mask=True)

    diff = np.max(np.abs(fixed.rgb.astype(np.int16) - changed.rgb), axis=-1)
    masks = {"object_union": original_mask | current_mask, "changed": diff >= 16}
    rows = []
    for angle in ANGLES:
        data = {
            "seed": cfg["seed"],
            "object": cfg["object"],
            "goal": cfg["goal"],
            "color": cfg["color"],
            "goal_color": cfg["goal_color"],
            "direction": cfg["direction"],
            "distractors": cfg["distractors"],
            "angle_degrees": angle,
            "rollout_success": int(success),
            "motion_m": distance,
            "latest_object_pixels": counts[angle],
        }
        for state, query, obj in (
            ("static", fixed, original_mask),
            ("post_action", changed, current_mask),
        ):
            rows.append(
                _evaluate(
                    dict(data, condition=state),
                    query,
                    dict(masks, object=obj),
                    stored + [recent[angle][-1]],
                    preds[angle],
                )
            )
        if examples is not None:
            out = examples / f"seed-{cfg['seed']}-turn-{angle}"
            out.mkdir(parents=True, exist_ok=True)
            # Complete input for replay. The only query field is its requested pose.
            observed = stored + recent[angle]
            np.savez_compressed(
                out / "inputs.npz",
                rgb=np.stack([v.rgb for v in observed]),
                depth=np.stack([v.depth for v in observed]),
                poses=np.stack([v.camera.camera_to_world for v in observed]),
                K=target.intrinsics,
                query_pose=target.camera_to_world,
            )
            images = {k: v[0] for k, v in preds[angle].items()}
            images.update({f"prior_{j}": x.rgb for j, x in enumerate(stored)})
            images.update(
                last_input=recent[angle][-1].rgb,
                static=fixed.rgb,
                post_action=changed.rgb,
                object_union=masks["object_union"].astype(np.uint8) * 255,
                changed=masks["changed"].astype(np.uint8) * 255,
            )
            for name, img in images.items():
                Image.fromarray(img).save(out / (name + ".png"))
    poses = {
        "seed": cfg["seed"],
        "intrinsics": target.intrinsics.tolist(),
        "target": target.camera_to_world.tolist(),
        "prior": [v.camera_to_world.tolist() for v in bank],
        "recent": {
            str(angle): [v.camera_to_world.tolist() for v in views]
            for angle, views in paths.items()
        },
    }
    return rows, poses


def aggregate(rows):
    def avg(key):
        return float(np.mean([r[key] for r in rows]))

    result = {
        "pairs": len(rows),
        "latest_visible": avg("last_visible_fraction"),
        "memory_visible": avg("memory_visible_fraction"),
    }
    for key in METHODS:
        mse = avg(key + "_mse")
        result[key + "_pooled_mse"] = mse
        result[key + "_pooled_psnr_db"] = float(10 * np.log10(255**2 / mse))
        result[key + "_mean_psnr_db"] = avg(key + "_psnr_db")
        for region in (
            "changed",
            "object",
            "object_union",
            "last_visible",
            "last_hidden",
        ):
            pairs = [
                (r[key + "_" + region + "_mse"], r[region + "_pixels"])
                for r in rows
                if r[region + "_pixels"]
            ]
            if pairs:
                values, weights = zip(*pairs, strict=True)
                result[key + "_" + region + "_pooled_mse"] = float(
                    np.average(values, weights=weights)
                )
    for method in METHODS[:-1]:
        result[method + "_over_memory_mse"] = avg(method + "_mse") / avg("memory_mse")
        result["memory_wins_vs_" + method] = sum(
            r["memory_mse"] < r[method + "_mse"] for r in rows
        )
    return result


def summarize(rows):
    results = {
        "scenes": len({r["seed"] for r in rows}),
        "rollout_successes": len({r["seed"] for r in rows if r["rollout_success"]}),
        "latest_frames_with_object": sum(
            r["latest_object_pixels"] > 0 for r in rows if r["condition"] == "static"
        ),
        "resolution": [320, 240],
        "mujoco": mujoco.__version__,
        "numpy": np.__version__,
        "groups": {},
    }
    for state in ("static", "post_action", "both"):
        for angle in (*ANGLES, "both"):
            group = [
                r
                for r in rows
                if (r["condition"] == state or state == "both")
                and (r["angle_degrees"] == angle or angle == "both")
            ]
            results["groups"][f"{state}_{angle}"] = aggregate(group)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("revisit-run"))
    parser.add_argument("--scenes", type=int, default=N_SCENES)
    args = parser.parse_args()
    if not 1 <= args.scenes <= N_SCENES:
        parser.error(f"--scenes must be in [1,{N_SCENES}]")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        parser.error("Please choose a new or empty output directory")
    rows, cameras = [], []
    with (args.out / "trials.csv").open("w", encoding="utf-8", newline="") as csvfile:
        for index in range(args.scenes):
            batch, cam = run_scene(index, args.out / "examples" if index == 0 else None)
            if index == 0:
                writer = csv.DictWriter(csvfile, fieldnames=list(batch[0]))
                writer.writeheader()
            writer.writerows(batch)
            csvfile.flush()
            rows.extend(batch)
            cameras.append(cam)
            print(f"{index + 1}/{args.scenes} seed {FIRST_SEED + index}", flush=True)
    results = summarize(rows)
    for name, data in [("cameras", cameras), ("summary", results)]:
        (args.out / (name + ".json")).write_text(
            json.dumps(data, allow_nan=False, indent=2) + "\n"
        )
    print(json.dumps(results["groups"]["both_both"], indent=2))


if __name__ == "__main__":
    main()
