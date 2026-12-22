"""Friction-only Panda rollouts, synchronized sensors, and HDF5 episodes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from .planner import plan
from .scene import LINKS, describe, normalize
from .world import build


# Camera labels use the per-body IDs assigned by describe(). All rendered
# pixels from components of the same object have a single instance ID.
def _labels(m, scene):
    lut = np.zeros(m.ngeom, dtype=np.uint8)
    lut[m.geom("table").id] = 1
    for name in LINKS:
        lut[m.geom_bodyid == m.body(name).id] = 2
    for obj in scene["objects"]:
        lut[m.geom_bodyid == m.body(obj["name"]).id] = obj["segment"]
    return lut


def _record_images(h, m, scene, qpos):
    """Render an identical copy of each recorded pose via the native renderer."""
    cam = scene["camera"]
    shape = (len(qpos), cam["height"], cam["width"])
    rgb = h.create_dataset(
        "rgb", shape=(*shape, 3), dtype="u1", chunks=(1, *shape[1:], 3), compression="lzf"
    )
    depth = h.create_dataset(
        "depth", shape=shape, dtype="<f4", chunks=(1, *shape[1:]), compression="lzf", shuffle=True
    )
    mask = h.create_dataset(
        "segmentation", shape=shape, dtype="u1", chunks=(1, *shape[1:]), compression="lzf"
    )
    depth.attrs["units"] = "m, optical-axis distance"
    mask.attrs["labels"] = json.dumps(scene["segments"])
    if "wrist_camera" in scene:
        wrist_rgb = h.create_dataset(
            "wrist_rgb", shape=(*shape, 3), dtype="u1", chunks=(1, *shape[1:], 3), compression="lzf"
        )
    lut = _labels(m, scene)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0
    d = mj.MjData(m)
    with mj.Renderer(m, height=shape[1], width=shape[2]) as r:
        for i, q in enumerate(qpos):
            d.qpos[:] = q
            mj.mj_forward(m, d)
            r.update_scene(d, camera="observer", scene_option=opt)
            rgb[i] = r.render()
            r.enable_depth_rendering()
            depth[i] = r.render()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            seg = r.render()
            r.disable_segmentation_rendering()
            labels = np.zeros(seg.shape[:2], dtype=np.uint8)
            valid = seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)
            labels[valid] = lut[seg[:, :, 0][valid]]
            mask[i] = labels
            if "wrist_camera" in scene:
                r.update_scene(d, camera="wrist", scene_option=opt)
                wrist_rgb[i] = r.render()


def _contact_sensors(m, d, target_id, goal_id, finger_ids, force, tactile):
    """Contact normal forces in N. Each point is splatted over nearby taxels.

    The maps spatially bin solver point forces. They are an observation model,
    not measured elastomer pressure or a finite-element contact simulation.
    """
    ft = np.empty(6)
    supported = False
    for ci in range(d.ncon):
        contact = d.contact[ci]
        a = m.geom_bodyid[contact.geom1]
        b = m.geom_bodyid[contact.geom2]
        if a != target_id and b != target_id:
            continue
        other = b if a == target_id else a
        if other == goal_id:
            mj.mj_contactForce(m, d, ci, ft)
            supported |= ft[0] > 1e-4
        if other not in finger_ids:
            continue
        j = finger_ids[other]
        mj.mj_contactForce(m, d, ci, ft)
        normal = max(0.0, float(ft[0]))
        force[j] += normal
        if tactile is None or normal <= 0:
            continue
        R = d.xmat[other].reshape(3, 3)
        x, _, z = R.T @ (contact.pos - d.xpos[other])
        # Each pad is 17 x 18 mm. Use a smooth 0.95-cell kernel. Normalize
        # even edge contacts to preserve total normal force exactly.
        u = np.clip((x / 0.017 + 0.5) * 16 - 0.5, 0, 15)
        v = np.clip(((0.0445 - z) / 0.018 + 0.5) * 16 - 0.5, 0, 15)
        ax = np.arange(16, dtype=np.float64)
        kernel = np.exp(-0.5 * ((ax[None, :] - u) ** 2 + (ax[:, None] - v) ** 2) / 0.95**2)
        tactile[j] += kernel * (normal / kernel.sum())
    return bool(supported)


def _evaluate(config, scene, arrays, final_speed):
    objects, force = arrays["objects"], arrays["force"]
    target = scene["objects"][0]
    goal = scene["objects"][1]
    obj = objects[:, 0, :]
    lift = obj[:, 2] - obj[0, 2]
    dist = float(np.linalg.norm((obj[-1, :2] - objects[-1, 1, :2]).astype(float)))
    # Conservative circular footprint, also valid in the square receptacles.
    bound = {"mug": 0.054, "cylinder": 0.025, "block": np.sqrt(2) * 0.024}[target["kind"]]
    clear_radius = min(goal["size"][:2]) * 0.5 - goal["wall"] - bound
    tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * np.sum(obj[-1, 3:5] ** 2), -1, 1))))
    half_h = target["size"][2] / 2
    support_height = goal.get("support_height", goal["wall"])
    final_height_error = abs(float(obj[-1, 2]) - half_h - support_height)
    tail = max(2, round(config["fps"] * 0.25))
    both = np.min(force, axis=1) > 0.2
    held = both & (lift > 0.06)
    # Require a sustained airborne grasp. Merely pushing a block toward the
    # destination or wedging it on the rim does not qualify.
    n = max(2, round(config["fps"] * 0.15))
    simultaneous = bool(
        np.any(np.convolve(held.astype(np.int32), np.ones(n, dtype=np.int32), "valid") == n)
    )
    checks = {
        "bilateral_grasp": bool(both.any()),
        "lifted_while_grasped": simultaneous,
        "inside_goal": bool(dist < clear_radius and final_height_error < 0.003),
        "upright": bool(tilt < 10.0),
        "released": bool(
            force[-tail:].max() < 0.05 and arrays["qpos"][-1, 7:].sum() > target["size"][1] + 0.004
        ),
        "supported": bool(np.all(arrays["goal_contact"][-tail:])),
        "settled": bool(
            final_speed < 0.015
            and np.max(np.linalg.norm(obj[-tail:, :3] - obj[-1, :3], axis=1)) < 0.002
        ),
    }
    reasons = [name for name, passed in checks.items() if not passed]
    return {
        "success": not reasons,
        "frames": len(force),
        "duration": float((len(force) - 1) / config["fps"]),
        "peak_force": float(force.max()),
        "peak_forces": force.max(axis=0).tolist(),
        "peak_total_force": float(force.sum(axis=1).max()),
        "max_lift": float(lift.max()),
        "goal_error": dist,
        "reason": "ok" if not reasons else ", ".join(reasons),
        "seed": config["seed"],
        "checks": checks,
        "final_tilt_deg": tilt,
        "final_speed": final_speed,
        "held_frames": int(held.sum()),
        "bilateral_frames": int(both.sum()),
        "fps": config["fps"],
        "physics_hz": scene["physics_hz"],
        "engine": "MuJoCo " + mj.__version__,
    }


def _rollout(m, nsub, config, scene, retain, *, replay=None):
    if replay is None:
        if config.get("grip") in ("firm", "precision"):
            from control_lab.grip import plan as firm_plan
            controls, reference, phases = firm_plan(m, scene, precision=config.get("grip") == "precision")
        else:
            controls, reference, phases = plan(m, scene)
    else:
        controls, reference, phases = replay["controls"], replay["reference"], replay["phases"]
    frames = len(controls)
    ids = [m.body(x["name"]).id for x in scene["objects"]]
    link_ids = [m.body(name).id for name in LINKS]
    finger_ids = {link_ids[-2]: 0, link_ids[-1]: 1}
    d = mj.MjData(m)
    if replay is None:
        d.qpos[:9] = controls[0]
    else:
        d.qpos[:] = replay["initial_qpos"]
        d.qvel[:] = replay["initial_qvel"]
    d.ctrl[:] = controls[0]
    arrays = {
        "time": np.arange(frames, dtype=np.float32) / config["fps"],
        "qpos": np.empty((frames, 9), np.float32),
        "qvel": np.empty((frames, 9), np.float32),
        "action": np.concatenate((controls[1:], controls[-1:])).astype(np.float32),
        "target_tcp": reference.astype(np.float32),
        "tcp": np.empty((frames, 7), np.float32),
        "links": np.empty((frames, len(LINKS), 7), np.float32),
        "objects": np.empty((frames, len(ids), 7), np.float32),
        "force": np.zeros((frames, 2), np.float32),
        "phase": phases,
        "goal_contact": np.zeros(frames, dtype=np.uint8),
    }
    if retain:
        arrays["tactile"] = np.zeros((frames, 2, 16, 16), np.float32)
        # Preserve exact float64 state and references for numerical replay.
        arrays["sim_qpos"] = np.empty((frames, m.nq))
        arrays["sim_qvel"] = np.empty((frames, m.nv))
        arrays["sim_ctrl"] = controls
        if "wrist_camera" in scene:
            arrays["wrist_pose"] = np.empty((frames, 7), np.float32)
    indices = np.asarray(link_ids + ids, dtype=np.int32)
    for i in range(frames):
        if i:
            previous = controls[i - 1]
            diff = (controls[i] - previous) / nsub
            for k in range(1, nsub + 1):
                d.ctrl[:] = previous + diff * k
                mj.mj_step(m, d)
        # mj_step reports contacts at the preceding internal time step.
        # Recompute all derived quantities at the exact timestamp being logged.
        mj.mj_forward(m, d)
        arrays["qpos"][i] = d.qpos[:9]
        arrays["qvel"][i] = d.qvel[:9]
        pose = np.column_stack((d.xpos[indices], d.xquat[indices][:, [1, 2, 3, 0]]))
        arrays["links"][i] = pose[: len(LINKS)]
        arrays["objects"][i] = pose[len(LINKS) :]
        arrays["tcp"][i, :3] = d.site("tcp").xpos
        arrays["tcp"][i, 3:] = arrays["links"][i, 8, 3:]
        arrays["goal_contact"][i] = _contact_sensors(
            m,
            d,
            ids[0],
            ids[1],
            finger_ids,
            arrays["force"][i],
            arrays["tactile"][i] if retain else None,
        )
        if retain:
            arrays["sim_qpos"][i] = d.qpos
            arrays["sim_qvel"][i] = d.qvel
            if "wrist_camera" in scene:
                cam = d.camera("wrist")
                q = np.empty(4)
                R = cam.xmat.reshape(3, 3) * np.array([1.0, -1.0, -1.0])
                mj.mju_mat2Quat(q, R.ravel())
                arrays["wrist_pose"][i] = [*cam.xpos, *q[1:], q[0]]
    speed = float(np.linalg.norm(d.joint("object_free").qvel[:3]))
    if not np.isfinite(d.qpos).all() or abs(d.time - (frames - 1) / scene["fps"]) > 1e-5:
        raise RuntimeError("Simulation failed its integration check")
    return arrays, _evaluate(config, scene, arrays, speed)


def simulate(config: dict, path: str | Path | None, *, render: bool = True) -> dict:
    """Run one seed, write HDF5 atomically, return measured task statistics.

    Use path=None, render=False for a fast physics-only assessment, without
    filesystem writes. A failed grasp still yields an episode and checks.
    """
    if path is None and render:
        raise ValueError("Set render=False when requesting statistics without an HDF5 path")
    c = normalize(config)
    scene = describe(c)
    model, nsub = build(c, scene, render)
    scene["physics_hz"] = nsub * c["fps"]
    arrays, summary = _rollout(model, nsub, c, scene, path is not None)
    if path is None:
        return summary
    return _write_episode(path, model, scene, c, arrays, summary, render)


def _write_episode(path, model, scene, c, arrays, summary, render, *, prediction=None):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".h5", delete=False) as f:
        tmp = Path(f.name)
    try:
        with h5py.File(tmp, "w") as h:
            h.attrs["schema"] = "tabletop-1.0"
            if prediction is not None:
                h.attrs["prediction"] = json.dumps(prediction, sort_keys=True)
            for key, obj in (("scene", scene), ("config", c), ("summary", summary)):
                h.attrs[key] = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
            for k, a in arrays.items():
                h.create_dataset(k, data=a, compression="lzf" if k == "tactile" else None)
            h["action"].attrs["semantics"] = (
                "Next 7 joint target angles (rad) and 2 jaw slide targets (m), linearly interpolated from sim_ctrl over the next frame. Last row holds."
            )
            h["tactile"].attrs["units"] = (
                "N per taxel, normalized Gaussian kernel over simulated target contact points"
            )
            # Spatial average per simulated cell, based on the 17 x 18 mm pad.
            # This does not estimate subcell or Hertzian contact stresses.
            pressure=h.create_dataset("pressure_kpa",data=arrays["tactile"]*(256000./(17*18)),compression="lzf")
            pressure.attrs["units"]="kPa estimated from N divided by nominal cell area"
            pressure.attrs["cell_area_mm2"]=17*18/256
            h["force"].attrs["units"] = "N normal force on the target [left, right]"
            h["phase"].attrs["names"] = json.dumps(scene["phases"])
            h["links"].attrs["names"] = json.dumps(LINKS)
            h["objects"].attrs["names"] = json.dumps([x["name"] for x in scene["objects"]])
            if render:
                _record_images(h, model, scene, arrays["sim_qpos"])
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return summary
