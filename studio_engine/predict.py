"""Model-based forward simulation from one complete physical state and a plan.

Example from the application root:
    python -m studio_engine.predict demo.h5 replay.h5
    python -m studio_engine.predict demo.h5 open.h5 --keep-open

This tests a simulator on its own dynamics. The initial state includes true
object poses and velocities, even when hidden from the camera. This is not a
learned video model or evidence that the simulated dynamics transfer to hardware.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import h5py
import mujoco as mj
import numpy as np

from .engine import _rollout, _write_episode
from .scene import describe, normalize
from .world import TCP_OFFSET, build


def _read_inputs(source, keep_open):
    """Single point of access to the source recording during prediction.

    sim_ctrl is the complete, commanded target trace in float64, *not*
    observed joint angles. Phase labels are copied only as plan annotations.
    """
    with h5py.File(source, "r") as h:
        c = normalize(json.loads(h.attrs["config"]))
        q = np.asarray(h["sim_qpos"][0], dtype=float)
        v = np.asarray(h["sim_qvel"][0], dtype=float)
        ctrl = np.asarray(h["sim_ctrl"][:], dtype=float)
        phases = np.asarray(h["phase"][:], dtype=np.uint8)
    if ctrl.ndim != 2 or ctrl.shape[1] != 9 or len(ctrl) < 2 or len(phases) != len(ctrl):
        raise ValueError("Expected T × 9 commanded joint targets with one phase label per sample")
    if not all(np.isfinite(x).all() for x in (q, v, ctrl)):
        raise ValueError("Invalid values in initial conditions or controls")
    if keep_open:
        ctrl[:, 7:9] = 0.039
    return c, {"initial_qpos": q, "initial_qvel": v, "controls": ctrl, "phases": phases}


def _tcp_from_commands(model, controls):
    """Compute reference TCP positions from forward kinematics of the plan."""
    planned = mj.MjData(model)
    xyz = np.empty((len(controls), 3))
    hand_id = model.body("hand").id
    for i, control in enumerate(controls):
        planned.qpos[:9] = control
        mj.mj_kinematics(model, planned)
        xyz[i] = planned.xpos[hand_id] + TCP_OFFSET * planned.xmat[hand_id].reshape(3, 3)[:, 2]
    return xyz


def predict(source_h5, output_h5, *, keep_open=False, render=True):
    """Simulate the controls from frame zero with no future state access.

    When keep_open is true both finger targets are held at 39 mm per side.
    The seven arm joint commands are unchanged. No body is constrained to the
    gripper, so grasp failure and placement failure emerge from the contacts.
    """
    if Path(source_h5).resolve() == Path(output_h5).resolve():
        raise ValueError("Choose a separate output file for the prediction")
    c, replay = _read_inputs(source_h5, keep_open)
    scene = describe(c)
    model, nsub = build(c, scene, render)
    if len(replay["initial_qpos"]) != model.nq or len(replay["initial_qvel"]) != model.nv:
        raise ValueError("Initial state shape is inconsistent with the episode configuration")
    scene["physics_hz"] = nsub * c["fps"]
    replay["reference"] = _tcp_from_commands(model, replay["controls"])
    arrays, summary = _rollout(model, nsub, c, scene, True, replay=replay)
    mode = "keep_open" if keep_open else "replay"
    provenance = {
        "mode": mode,
        "inputs": [
            "known scene, camera and contact parameters",
            "sim_qpos[0]",
            "sim_qvel[0]",
            "sim_ctrl[:]",
        ],
        "annotations": ["phase[:]"],
        "intervention": "Both jaw targets held at 0.039 m" if keep_open else "none",
        "scope": "Same-simulator forward integration with a complete initial state and known dynamics.",
    }
    summary["mode"] = mode
    return _write_episode(output_h5, model, scene, c, arrays, summary, render, prediction=provenance)


def _pose_error(predicted, reference):
    norm = np.linalg.norm(predicted - reference, axis=1)
    return {
        "object_rmse_m": float(np.sqrt(np.mean(norm * norm))),
        "object_final_error_m": float(norm[-1]),
        "object_max_error_m": float(norm.max()),
    }


def _pixels(source, predicted, name):
    """Accumulate errors one frame at a time. No float32 overflow on RGB."""
    obs, guess = source[name], predicted[name]
    if obs.shape != guess.shape:
        raise ValueError(f"Incompatible {name} dimensions")
    first = np.asarray(obs[0], dtype=np.float64)
    sums = np.zeros((2, 2))
    for i in range(1, len(obs)):
        target = np.asarray(obs[i], dtype=np.float64)
        for j, candidate in enumerate((guess[i], first)):
            delta = target - candidate
            sums[j, 0] += np.abs(delta).sum()
            sums[j, 1] += np.square(delta).sum()
    sums /= (len(obs) - 1) * first.size
    output = []
    for mae, mse in sums:
        if name == "rgb":
            output.append(
                {
                    "rgb_mae_8bit": float(mae),
                    "rgb_rmse_8bit": math.sqrt(mse),
                    "rgb_psnr_db": None if mse == 0 else 10.0 * math.log10(255.0**2 / mse),
                    "rgb_exact": bool(mse == 0),
                }
            )
        else:
            output.append({"depth_mae_m": float(mae), "depth_rmse_m": math.sqrt(mse)})
    return output


def compare(source_h5, predicted_h5):
    """Score samples 1...T-1 against source and a first-frame repeat.

    For changed controls, the result measures divergence from the original
    outcome. The original trajectory cannot validate a counterfactual.
    """
    with h5py.File(source_h5, "r") as obs, h5py.File(predicted_h5, "r") as pred:
        if obs["time"].shape != pred["time"].shape or not np.allclose(obs["time"][:], pred["time"][:]):
            raise ValueError("Source and prediction must use the same timestamps")
        mode = json.loads(pred.attrs.get("prediction", "{}")).get("mode", "unspecified")
        truth = np.asarray(obs["objects"][:, 0, :3], dtype=np.float64)
        forecast = np.asarray(pred["objects"][:, 0, :3], dtype=np.float64)
        outcomes = {
            "forecast": _pose_error(forecast[1:], truth[1:]),
            "frozen": _pose_error(truth[:1], truth[1:]),
        }
        for field in ("rgb", "depth"):
            if field in obs and field in pred:
                guess, static = _pixels(obs, pred, field)
                outcomes["forecast"].update(guess)
                outcomes["frozen"].update(static)
        return dict(
            mode=mode,
            frames_scored=len(truth) - 1,
            first_frame_excluded=True,
            interpretation="counterfactual divergence"
            if mode == "keep_open"
            else "same-simulator error",
            **outcomes,
        )


def main():
    p = argparse.ArgumentParser(
        description="Predict a tabletop trajectory from initial state and commands."
    )
    p.add_argument("source", type=Path, help="Recorded input HDF5")
    p.add_argument("output", type=Path, help="Separate HDF5 for prediction")
    p.add_argument("--keep-open", action="store_true", help="Hold a 78 mm gap throughout the rollout")
    p.add_argument("--no-render", action="store_true", help="Skip camera streams")
    p.add_argument(
        "--no-score", action="store_true", help="Skip the separate comparison to observations"
    )
    args = p.parse_args()
    summary = predict(args.source, args.output, keep_open=args.keep_open, render=not args.no_render)
    report = {"summary": summary}
    if not args.no_score:
        report["comparison"] = compare(args.source, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
