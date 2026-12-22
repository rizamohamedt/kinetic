"""Does moving the stored points help when the robot actually drops the object?"""

import argparse, csv, json
from pathlib import Path

import numpy as np
from PIL import Image
from studio_engine.world import build
from studio_engine.scene import describe
from studio_engine.engine import _rollout
from studio_engine.planner import plan
from .apparatus import Sensor, config, camera_path, N_SCENES
from .reprojection import predict
from .transport import forecast

METHODS = ["memory", "command", "feedback"]


def series(index, stress, out):
    cfg = config(index)
    if stress:
        cfg.update(mass=0.42, friction=0.15)
    scene = describe(cfg)
    model, nsub = build(cfg, scene, True)
    scene["physics_hz"] = nsub * cfg["fps"]
    ctrl, ref, _ = plan(model, scene)
    import mujoco

    start = mujoco.MjData(model)
    start.qpos[:9] = ctrl[0]
    query, bank, paths = camera_path(cfg, scene)
    observations = {}
    preds = {}
    with Sensor(model, query) as sensor:
        saved = [sensor.render(start.qpos, c) for c in bank]
        for angle, route in paths.items():
            views = saved + [sensor.render(start.qpos, route[-1])]
            observations[angle] = views
            preds[angle] = dict(
                memory=predict(views, query)[0],
                command=forecast(views, query, ref, ctrl[:, 7:])[0],
            )
        # Both forecasts have now been rendered. Only the final observer gets force history.
        actual, result = _rollout(model, nsub, cfg, scene, True)
        np.testing.assert_array_equal(start.qpos, actual["sim_qpos"][0])
        np.testing.assert_array_equal(ctrl, actual["sim_ctrl"])
        for angle, views in observations.items():
            preds[angle]["feedback"] = forecast(
                views, query, ref, ctrl[:, 7:], actual["force"]
            )[0]
        initial, old = sensor.render(start.qpos, query, mask=True)
        target, new = sensor.render(actual["sim_qpos"][-1], query, mask=True)
    mask = old | new
    case = "slippery" if stress else "standard"
    for angle, items in preds.items():
        record = dict(
            seed=cfg["seed"],
            object=cfg["object"],
            condition=case,
            turn=angle,
            success=int(result["success"]),
            pixels=int(mask.sum()),
        )
        for key, img in items.items():
            e = (img.astype(float) - target.rgb) ** 2
            record[key + "_mse"] = e.mean()
            record[key + "_object_mse"] = e[mask].mean()
        if index == 0 and angle == 45:
            for name, img in dict(
                **items,
                truth=target.rgb,
                before=initial.rgb,
                mask=mask.astype("uint8") * 255,
            ).items():
                Image.fromarray(img).save(out / (case + "-" + name + ".png"))
            np.savez_compressed(
                out / (case + "-inputs.npz"),
                rgb=[x.rgb for x in observations[angle]],
                depth=[x.depth for x in observations[angle]],
                calib=[x.camera.camera_to_world for x in observations[angle]],
                K=query.intrinsics,
                pose=query.camera_to_world,
                tcp=ref,
                jaws=ctrl[:, 7:],
                forces=actual["force"],
            )
        yield record


def aggregate(rows):
    stats = {}
    for condition in ("standard", "slippery"):
        group = [x for x in rows if x["condition"] == condition]
        assert len(group) == 2 * N_SCENES
        n = sum(int(x["pixels"]) for x in group)
        for key in METHODS:
            mse = float(np.mean([float(x[key + "_mse"]) for x in group]))
            err = (
                sum(int(x["pixels"]) * float(x[key + "_object_mse"]) for x in group) / n
            )
            stats.setdefault(condition, {})[key] = dict(
                mse=mse,
                psnr_db=float(10 * np.log10(255**2 / mse)),
                object_mse=err,
                object_gain=float(
                    sum(int(x["pixels"]) * float(x["memory_object_mse"]) for x in group)
                    / n
                    / err
                ),
                object_wins=sum(
                    float(x[key + "_object_mse"]) < float(x["memory_object_mse"])
                    for x in group
                ),
            )
        stats[condition]["successful_placements"] = len(
            {x["seed"] for x in group if int(x["success"])}
        )
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for i in range(N_SCENES):
        for stress in [False, True]:
            rows.extend(series(i, stress, out))
        print(i + 1, flush=True)
    with (out / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    report = json.dumps(aggregate(rows), indent=2)
    (out / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
