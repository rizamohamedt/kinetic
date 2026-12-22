"""Record a headless Panda transfer and sample both simulated pads at 100 Hz."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from itertools import pairwise
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio_engine import LINKS, simulate
from studio_engine.engine import _contact_sensors
from studio_engine.world import build

TOUCH_HZ = 100
GROUP = "tactile_100hz"


def _states(model, nsub, controls, position, velocity):
    """Advance the exact Studio commands, including its frame-boundary solves."""
    live = mj.MjData(model)
    live.qpos[:] = position
    live.qvel[:] = velocity
    live.ctrl[:] = controls[0]
    mj.mj_forward(model, live)
    yield live
    for previous, target in pairwise(controls):
        delta = (target - previous) / nsub
        for k in range(1, nsub + 1):
            live.ctrl[:] = previous + delta * k
            mj.mj_step(model, live)
            if k == nsub:
                mj.mj_forward(model, live)
            yield live


def _record(episode):
    """Reintegrate the plan and verify every frame against the original run."""
    config = json.loads(episode.attrs["config"])
    scene = json.loads(episode.attrs["scene"])
    model, nsub = build(config, scene, render=False)
    physics_hz = nsub * config["fps"]
    stride, remainder = divmod(physics_hz, TOUCH_HZ)
    if remainder or not np.isclose(model.opt.timestep * physics_hz, 1.0):
        raise ValueError(
            f"{physics_hz} Hz physics cannot sample at exactly {TOUCH_HZ} Hz"
        )

    controls = episode["sim_ctrl"][:]
    position = episode["sim_qpos"][:]
    velocity = episode["sim_qvel"][:]
    last_step = (len(controls) - 1) * nsub
    steps = np.arange(0, last_step + 1, stride, dtype=np.int64)
    times = np.full(len(steps), np.nan)
    forces = np.zeros((len(steps), 2), dtype=np.float32)
    maps = np.zeros((len(steps), 2, 16, 16), dtype=np.float32)
    scratch = mj.MjData(model)
    fingers = {model.body(name).id: j for j, name in enumerate(LINKS[-2:])}
    target, goal = [model.body(obj["name"]).id for obj in scene["objects"][:2]]
    states = _states(model, nsub, controls, position[0], velocity[0])
    for step, live in enumerate(states):
        frame, offset = divmod(step, nsub)
        if offset == 0 and not (
            np.array_equal(live.qpos, position[frame])
            and np.array_equal(live.qvel, velocity[frame])
        ):
            raise RuntimeError(f"Trajectory mismatch at controller frame {frame}")
        if step % stride:
            continue
        row = step // stride
        times[row] = live.time
        observed = live
        if offset:
            # mj_step leaves contacts at the previous instant. Recompute at
            # this state without changing the live solver's warm start.
            mj.mj_copyData(scratch, model, live)
            mj.mj_forward(model, scratch)
            observed = scratch
        _contact_sensors(model, observed, target, goal, fingers, forces[row], maps[row])

    if not np.allclose(times, steps * model.opt.timestep, rtol=0, atol=1e-9):
        raise RuntimeError("Unexpected MuJoCo clock or missing tactile sample")
    shared = steps % nsub == 0
    original = steps[shared] // nsub
    if not (
        np.array_equal(forces[shared], episode["force"][:][original])
        and np.array_equal(maps[shared], episode["tactile"][:][original])
    ):
        raise RuntimeError("Shared contact observations changed during replay")
    sums = maps.sum(axis=(2, 3), dtype=np.float64)
    if not np.isfinite(maps).all() or not np.allclose(
        sums, forces, rtol=1e-5, atol=1e-7
    ):
        raise RuntimeError("Tactile grid does not conserve normal force")

    group = episode.create_group(GROUP)
    group.attrs.update(
        sample_hz=TOUCH_HZ,
        physics_hz=physics_hz,
        stride_steps=stride,
        controller_hz=config["fps"],
        pads=json.dumps(LINKS[-2:]),
    )
    group["step"] = steps
    group["time"] = times
    group["time"].attrs["units"] = "s from MuJoCo clock"
    group["force"] = forces
    group["force"].attrs["units"] = episode["force"].attrs["units"]
    grid = group.create_dataset("tactile", data=maps, compression="lzf")
    grid.attrs["units"] = episode["tactile"].attrs["units"]
    return {
        "physics_hz": physics_hz,
        "controller_hz": config["fps"],
        "controller_frames": len(controls),
        "sample_hz": TOUCH_HZ,
        "samples": len(steps),
        "max_pad_error_n": np.max(np.abs(sums - forces), axis=0).tolist(),
    }


def capture(config, output):
    """Write a verified episode to a new file and return capture diagnostics."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / "episode.h5"
        result = simulate(config, path, render=False)
        with h5py.File(path, "r+") as episode:
            info = _record(episode)
        # Publish only complete data. A concurrent writer cannot be overwritten.
        os.link(path, output)
    return {**info, "success": result["success"], "duration_s": result["duration"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New HDF5 file")
    parser.add_argument(
        "--grip", choices=["standard", "firm", "precision"], default="standard"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=20, help="Studio command rate in Hz")
    args = parser.parse_args()
    try:
        result = capture(
            {"seed": args.seed, "grip": args.grip, "fps": args.fps}, args.out
        )
    except FileExistsError:
        parser.error(f"Output already exists: {args.out}")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
